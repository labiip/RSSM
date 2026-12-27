import pickle
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


class DifferentiablePhysioExtractor(nn.Module):
    
    # Whole-sequence 1D RFFT + adaptive Hann window + spectral noise-floor removal
    # Fixes low-frequency (respiration) leakage from short-window STFT and the HR bias caused by a flat noise floor
    def __init__(self, fs=30.0):
        """Build the extractor.

        Args:
            fs: default sampling rate (Hz). forward can override it with dynamic_fs
                to match other frame rates or resampled signals.
        """
        super().__init__()
        self.fs = fs

    def forward(self, bvp_signals, freq_range=(0.7, 3.0), dynamic_fs=None,
                temperature=0.05):
        
        fs = float(dynamic_fs) if dynamic_fs is not None else self.fs
        seq_len = bvp_signals.shape[-1]
        device = bvp_signals.device
        dtype = bvp_signals.dtype

        # 1. Remove mean and normalize
        #    Mean removal drops DC and slow baseline drift; dividing by std unifies amplitude
        #    across subjects/lighting so peak height does not follow signal gain (+1e-8 against div-by-zero)
        bvp_zero = bvp_signals - bvp_signals.mean(dim=-1, keepdim=True)
        bvp_norm = bvp_zero / (bvp_zero.std(dim=-1, keepdim=True) + 1e-8)

        # 2. Hann window over the whole sequence
        #    The Hann window tapers both ends and cuts spectral leakage; windowing the whole
        #    10 s clip at once (no short-window STFT) keeps respiration out of the heart band
        window = torch.hann_window(seq_len, device=device, dtype=dtype)
        bvp_windowed = bvp_norm * window

        # 3. High-resolution FFT (zero-pad to ≥1024 points, resolution ~0.029 Hz)
        #    Zero padding adds no real information but interpolates the frequency axis more densely → finer peaks;
        #    at 30fps, 1024 points give 0.0293 Hz ≈ 1.76 bpm, the resolvable floor for HR.
        #    (300 frames give 1<<ceil(log2(300))=512, below the 1024 floor, so max lifts it to 1024)
        n_fft = max(1024, 1 << math.ceil(math.log2(seq_len)))
        # AMP (FP16) guard: rfft is numerically more stable in FP32
        bvp_fft_in = bvp_windowed.float() if bvp_windowed.dtype != torch.float32 else bvp_windowed
        fft_out = torch.fft.rfft(bvp_fft_in, n=n_fft, dim=-1)
        power_spectrum = torch.abs(fft_out) ** 2  # (B, N_fft//2+1)

        # Frequency axis: rfft keeps 0~fs/2 only (real-signal spectrum symmetry), one entry per power bin
        freqs = torch.linspace(0, fs / 2, n_fft // 2 + 1,
                               device=device, dtype=dtype)

        # 4. Extract the target physiological band
        #    Keep [0.7, 3.0] Hz (≈42–180 bpm) only, excluding DC/respiration/high-frequency noise
        freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
        if not torch.any(freq_mask):
            # Empty band (bad config): return 0 so downstream computation does not crash
            return torch.full((bvp_signals.shape[0],), 0.0,
                              device=device, dtype=dtype)

        valid_freqs = freqs[freq_mask]                     # (M,) in-band frequencies
        power_masked = power_spectrum[:, freq_mask]         # (B, M) in-band power

        # 5. Spectral noise-floor removal
        #    Use the mean in-band power as the noise floor and subtract it with ReLU: a flat
        #    noise floor can no longer bias the frequency centroid, weights focus on real peaks
        noise_floor = power_masked.mean(dim=-1, keepdim=True)
        power_clean = F.relu(power_masked - noise_floor)

        # 6. Softmax-weighted frequency centroid
        #    Normalize by the max in-band power to [0,1], then divide by the temperature and softmax:
        #    temperature → 0 approaches a hard argmax (highest peak only), a large temperature averages peaks.
        #    This "soft argmax" is differentiable, gradients reach the BVP prediction and support the end-to-end HR loss.
        #    temperature is a parameter rather than a constant, so training can be smooth and inference sharp
        power_norm = power_clean / (power_clean.max(dim=-1, keepdim=True)[0] + 1e-8)
        weights = F.softmax(power_norm / max(temperature, 1e-4), dim=-1)  # (B, M) per-bin weights
        pred_hr_hz = torch.sum(weights * valid_freqs.unsqueeze(0), dim=-1)  # (B,) main frequency in Hz

        return pred_hr_hz * 60.0    # Hz → bpm


class KalmanFilter1D:
    
    # Kalman filter used to smooth inference-time outputs
    def __init__(self, process_variance=1e-3, measurement_variance=1e-1):
       
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.estimated_measurement = 0.0
        self.posteri_error_estimate = 1.0
        self.is_initialized = False

    def update(self, measurement):
        
        if not self.is_initialized:
            # Take the first observation as the initial value instead of converging up from 0, which lags for a long time
            self.estimated_measurement = measurement
            self.is_initialized = True
            return self.estimated_measurement

        # Predict step: the state is a random walk and stays put, prior error covariance accumulates process noise
        priori_estimate = self.estimated_measurement
        priori_error_estimate = self.posteri_error_estimate + self.process_variance

        # Kalman gain: prior uncertainty as a fraction of total uncertainty
        blending_factor = priori_error_estimate / (
            priori_error_estimate + self.measurement_variance
        )
        # Update step: weight prior prediction against this observation by the gain
        self.estimated_measurement = priori_estimate + blending_factor * (
            measurement - priori_estimate
        )
        # Posterior error covariance (uncertainty drops after the fusion)
        self.posteri_error_estimate = (1 - blending_factor) * priori_error_estimate

        return self.estimated_measurement


def safe_torch_load(path, map_location=None):
    
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Older PyTorch has no weights_only keyword
        return torch.load(path, map_location=map_location)
    except (RuntimeError, pickle.UnpicklingError, EOFError, ValueError):
        # Checkpoints with custom classes cannot use weights_only=True, degrade the load
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)