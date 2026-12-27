import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from frame_stem import FrameStem
from temporal_stem import MultiScaleTemporalStem
from parallel_scan import parallel_complex_scan


# Lyapunov Stability

def apply_lyapunov_stability(A_real, epsilon=1e-4):
   
    # softplus(-A) ≈ |A| for negative A and ≈ 0 for positive A; negating gives a one-way smooth flip
    return -F.softplus(-A_real) - epsilon



# GRL: Gradient Reversal Layer
class GradientReversal(torch.autograd.Function):
   
    @staticmethod
    def forward(ctx, x, alpha=1.0):
        # Cache alpha for backward; forward is identity, values unchanged
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Negate upstream gradients then scale → downstream (feature extractor) gets the adversarial direction
        # Second return value is the alpha gradient; a scalar needs none → None
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x, alpha=1.0):
   
    return GradientReversal.apply(x, alpha)


class SubjectDiscriminator(nn.Module):
   
    def __init__(self, d_model=256, num_subjects=34, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_subjects),
        )

    def forward(self, x):
        """Args: x (B, D) pooled features (already passed GRL); Returns: (B, num_subjects) unnormalized logits."""
        return self.net(x)



class FreqDomainFeedForward(nn.Module):
   
    def __init__(self, d_model, seq_len=300):
        super().__init__()
        n_freq = seq_len // 2 + 1
        # Initial real part 0.1, imaginary 0 → initial filter ≈ 0.1× identity, ≈ 1.1x after residual,
        # band gain/phase is learned in training, avoiding a large early perturbation of the main signal
        self.re_weight = nn.Parameter(torch.ones(1, n_freq, 1) * 0.1)
        self.im_weight = nn.Parameter(torch.zeros(1, n_freq, 1))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """x (B,L,D) → (B,L,D); frequency weighting, then residual normalization."""
        B, L, D = x.shape
        orig_dtype = x.dtype
        # FFT supports fp32/fp64 only: promote AMP half-precision input to fp32, cast back at the end
        x_fft_in = x.float() if orig_dtype != torch.float32 else x
        x_fft = torch.fft.rfft(x_fft_in, dim=1)
        n_fft = x_fft.shape[1]
        # Complex weight (1, n_freq, 1) broadcasts over batch and channel dims; all channels share one frequency response
        complex_weight = torch.complex(
            self.re_weight[:, :n_fft, :],
            self.im_weight[:, :n_fft, :]
        )
        x_fft_w = x_fft * complex_weight
        # n=L must be given so the irFFT length stays exactly equal to the input (needed for the residual add)
        x_out = torch.fft.irfft(x_fft_w, n=L, dim=1)
        if orig_dtype != x_out.dtype:
            x_out = x_out.to(orig_dtype)
        return self.norm(x + x_out)



# GatedFusion: spatial + signal dual-path fusion
class GatedFusion(nn.Module):
   
    def __init__(self, d_model):
        super().__init__()
        # Input 2D (concat) → bottleneck D/4 → D-dim gate → Sigmoid squashes to (0,1)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid(),
        )

    def forward(self, spatial, signal):
        """spatial/signal: (B,T,D) → (B,T,D) elementwise gated sum."""
        # Concatenate along the feature dim so the gate sees both paths before deciding
        gate_in = torch.cat([spatial, signal], dim=-1)
        g = self.gate_mlp(gate_in)
        # Complementary gate: both weights always sum to 1, keeping the output scale stable
        return g * spatial + (1 - g) * signal


# Dynamic Dt Predictor (original)
class DynamicDtPredictor(nn.Module):
    
    def __init__(self, d_model, dt_min=0.1, dt_max=1.0):
        super().__init__()
        self.dt_min = dt_min
        self.dt_max = dt_max
        # Two-layer bottleneck MLP: D → 16 → D, trailing Sigmoid keeps the output in (0,1)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x_mapped):
        """x_mapped (B,T,D) → dt (B,T,D); affine map from (0,1) to [dt_min, dt_max]."""
        dt_raw = self.mlp(x_mapped)
        return self.dt_min + dt_raw * (self.dt_max - self.dt_min)



# COB: Cardiac Oscillator Bank (the only added module, zero inference overhead)
def cardiac_oscillator_init(d_model, fs=30.0, f_min=0.7, f_max=3.0, decay=0.95):
    
    # Cover the heart band evenly so frequency coverage is complete
    freqs_hz = torch.linspace(f_min, f_max, d_model)
    # Add small random jitter to break the symmetry/redundancy of strict equal spacing
    freqs_hz += torch.randn(d_model) * (f_max - f_min) / (d_model * 2)
    # Clamp near the heart band after jitter (0.8×~1.2×) so it cannot drift into unrelated bands
    freqs_hz = freqs_hz.clamp(f_min * 0.8, f_max * 1.2)

    # Physical frequency (Hz) → discrete angular frequency (rad/step)
    omega = 2 * math.pi * freqs_hz / fs
    # All channels share one damping factor: Re(A)=ln(0.95)≈-0.0513, about 5% energy decay per step
    A_real_init = torch.full((d_model,), math.log(decay))
    A_imag_init = omega

    return A_real_init, A_imag_init



class RSSMBlock(nn.Module):
    
    def __init__(self, d_model, seq_len=300, use_fdf=True, fs=30.0,
                 ln_instead_of_fdf=False, fp64_numeric=False):
        super().__init__()
        self.d_model = d_model
        self.fs = fs
        # Ablation/debug switches:
        #   ln_instead_of_fdf=True -> LayerNorm replaces the frequency-domain feedforward (NO_FDF ablation path)
        #   fp64_numeric=True      -> compute internally in float64, only for numerical stability debugging
        self.ln_instead_of_fdf = bool(ln_instead_of_fdf)
        self.fp64_numeric = bool(fp64_numeric)

        # COB init: cardiac oscillator bank covering heart-rate band
        # (A_real/A_imag are learnable parameters, initial values come from COB or random init)
        self.A_real_param = nn.Parameter(torch.empty(d_model))
        self.A_imag_param = nn.Parameter(torch.empty(d_model))
        self._init_A_params()

        # B: input drive gain; C: state readout gain (both per-channel complex)
        self.B_real = nn.Parameter(torch.empty(d_model))
        self.B_imag = nn.Parameter(torch.empty(d_model))
        self.C_real = nn.Parameter(torch.empty(d_model))
        self.C_imag = nn.Parameter(torch.empty(d_model))
        self._init_real_params()

        # REAL_ONLY=1 ablation: freeze the imaginary part (A_imag/B_imag/C_imag=0), SSM degrades to a pure real state machine
        if os.environ.get("REAL_ONLY", "0") == "1":
            for _p in (self.A_imag_param, self.B_imag, self.C_imag):
                _p.data.zero_()
                _p.requires_grad_(False)

        # Dynamic step predictor + frequency-domain feedforward (last block has FDF off, left to final_fdf)
        self.dt_predictor = DynamicDtPredictor(d_model=d_model)
        if use_fdf:
            self.fdf = FreqDomainFeedForward(d_model, seq_len)
        elif self.ln_instead_of_fdf:
            # NO_FDF ablation: same-dim LayerNorm replaces the frequency-domain feedforward, parameter count stays comparable
            self.fdf = nn.LayerNorm(d_model)
        else:
            self.fdf = nn.Identity()
        # fp64 debug mode: convert all parameters of this block to float64
        if self.fp64_numeric:
            self.double()

    def _init_A_params(self):
       
        with torch.no_grad():
            if os.environ.get("RANDOM_A", "0") == "1":
                # Ablation variant: no heart-band prior, A real/imag both uniform in [-1.5,1.5]
                nn.init.uniform_(self.A_real_param, -1.5, 1.5)
                nn.init.uniform_(self.A_imag_param, -1.5, 1.5)
            else:
                A_real, A_imag = cardiac_oscillator_init(self.d_model, fs=self.fs)
                self.A_real_param.copy_(A_real)
                self.A_imag_param.copy_(A_imag)

    def _init_real_params(self):
       
        with torch.no_grad():
            nn.init.uniform_(self.B_real, -0.1, 0.1)
            nn.init.uniform_(self.B_imag, -0.1, 0.1)
            nn.init.uniform_(self.C_real, -0.1, 0.1)
            nn.init.uniform_(self.C_imag, -0.1, 0.1)
            # Complex magnitude; proportional scaling keeps the phase (real/imag ratio) and only cuts amplitude
            B_mag = torch.sqrt(self.B_real**2 + self.B_imag**2)
            C_mag = torch.sqrt(self.C_real**2 + self.C_imag**2)
            if (B_mag > 1.0).any():
                idx = B_mag > 1.0
                self.B_real[idx] /= B_mag[idx]
                self.B_imag[idx] /= B_mag[idx]
            if (C_mag > 1.0).any():
                idx = C_mag > 1.0
                self.C_real[idx] /= C_mag[idx]
                self.C_imag[idx] /= C_mag[idx]

    def forward(self, xr, xi):
        # fp64_numeric debug mode: compute in double internally, cast back to the original dtype on return
        if self.fp64_numeric and xr.dtype == torch.float32:
            y_re, y_im = self._forward_impl(xr.double(), xi.double())
            return (y_re.to(xr.dtype), y_im.to(xr.dtype))
        return self._forward_impl(xr, xi)

    def _forward_impl(self, xr, xi):
        
        B, L, _ = xr.shape

        # Dynamic Δt from input magnitude
        # Magnitude |x| encodes the energy of both paths and proxies "current-frame reliability" for the dt predictor
        modulus = torch.sqrt(xr**2 + xi**2)
        dt = self.dt_predictor(modulus)

        # Lyapunov stability + discretization
        # First push the parameterized A_real onto the negative half-plane; A_imag may be either sign (no stability requirement on it)
        A_real_stable = apply_lyapunov_stability(self.A_real_param)
        A_imag = self.A_imag_param

        # A·Δt: real part sets per-step amplitude decay, imaginary part sets per-step phase advance
        # ai_dt = A_imag·dt ⇒ effective frequency f_step = f·dt; dt<1 slows phase advance down
        ar_dt = A_real_stable * dt
        ai_dt = A_imag * dt
        # clamp(max=20) is defensive only (A_real<0 and dt>0 keeps it negative, so it never triggers);
        # exp_ar is the per-step amplitude decay factor, always ∈ (0,1)
        exp_ar = torch.exp(ar_dt.clamp(max=20.0))
        # Exact discretization: real/imag of exp((A_r+iA_i)Δt) instead of a Euler approximation, stable by construction
        a_re = exp_ar * torch.cos(ai_dt)
        a_im = exp_ar * torch.sin(ai_dt)

        # Input discretization: B_dt = B·Δt (first-order approximation of (exp(A·Δt)-1)/A·B, error negligible when |A·Δt|≪1)
        B_dt_re = self.B_real * dt
        B_dt_im = self.B_imag * dt
        # Complex multiply (B_dt_re + i·B_dt_im)·(xr + i·xi) expanded
        u_re = B_dt_re * xr - B_dt_im * xi
        u_im = B_dt_re * xi + B_dt_im * xr

        # Parallel SSM scan
        # cumprod/cumsum give all h_t in parallel, same as the serial recursion but without a Python loop
        h_re, h_im = parallel_complex_scan(a_re, a_im, u_re, u_im)

        # Complex readout (C_real + i·C_imag)·(h_re + i·h_im), i.e. frequency selection from the state
        y_re = self.C_real * h_re - self.C_imag * h_im
        y_im = self.C_real * h_im + self.C_imag * h_re

        # FDF
        # Same frequency filter on real and imaginary parts, keeping the two paths symmetric
        y_re = self.fdf(y_re)
        y_im = self.fdf(y_im)

        return y_re, y_im



class HRRegressionHead(nn.Module):
    
    def __init__(self, d_model=256, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, features):
        """features (B,T,D) → (B,); mean over time, then regress."""
        # Averaging over time removes frame order and keeps the clip-level summary, enough for a global quantity like HR
        pooled = features.mean(dim=1)
        return self.net(pooled).squeeze(-1)


# ═══════════════════════════════════════════════════════════════
# RSSM: full architecture (with COB init)
# ═══════════════════════════════════════════════════════════════
class RSSM(nn.Module):
    
    def __init__(self, d_model=256, seq_len=300, n_ssm_blocks=2,
                 use_fdf=True, roi_size=32, dropout=0.15, fs=30.0):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len

        # Path 1: Face → spatial features
        # Input (B,T,H,W,3) goes frame by frame through a lightweight 2D CNN, output (B,T,D) spatial feature sequence
        self.frame_stem = FrameStem(d_model=d_model, roi_size=roi_size,
                                    dropout=dropout)

        # Path 2: BGR signal → temporal features
        # Input (B,T,1) through multi-scale 1D convolution, output (B,T,D);
        # real/imag branches have independent parameters, learning CHROM and POS temporal patterns separately
        self.stem_real = MultiScaleTemporalStem(in_channels=1, d_model=d_model,
                                                dropout=dropout)
        self.stem_imag = MultiScaleTemporalStem(in_channels=1, d_model=d_model,
                                                dropout=dropout)

        # Dual-path fusion
        # Gated fusion at every timestep weights "face spatial features" against "matching-path temporal features"
        self.fuse_real = GatedFusion(d_model)
        self.fuse_imag = GatedFusion(d_model)
        self.fuse_norm_real = nn.LayerNorm(d_model)
        self.fuse_norm_imag = nn.LayerNorm(d_model)

        # SSM blocks (COB initialized)
        # All blocks except the last carry frequency-domain feedforward; the last one is left to final_fdf
        # so frequency filtering is not applied twice at the same position. use_fdf=False switches to LayerNorm (NO_FDF ablation).
        _nofdf = not use_fdf
        self.ssm_blocks = nn.ModuleList([
            RSSMBlock(d_model, seq_len,
                         use_fdf=bool(use_fdf) and i < n_ssm_blocks - 1,
                         ln_instead_of_fdf=_nofdf and i < n_ssm_blocks - 1,
                         fp64_numeric=_nofdf,
                         fs=fs)
            for i in range(n_ssm_blocks)
        ])

        # Final FDF
        # One more global frequency-domain filter after the SSM, sharpening the heart band and suppressing residual noise
        _final_cls = ((lambda: FreqDomainFeedForward(d_model, seq_len)) if use_fdf
                      else (lambda: nn.LayerNorm(d_model)))
        self.final_fdf_real = _final_cls()
        self.final_fdf_imag = _final_cls()

        # Denoising input projection (Stage 1 only)
        # Project the 1-D noisy waveform per frame into D dims, used in denoise pretraining mode only
        self.denoise_proj = nn.Linear(1, d_model)

        # BVP output head
        # Concat real+imag into 2D dims → normalize/regularize → linear regression to a 1-D waveform correction
        self.output_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(d_model * 2)
        self.fc_out = nn.Linear(d_model * 2, 1)

        # HR regression head
        self.hr_head = HRRegressionHead(d_model=d_model, dropout=dropout)

        self._init_output()

    def _init_output(self):
       
        nn.init.xavier_normal_(self.fc_out.weight, gain=0.1)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, face_roi=None, x_real=None, x_imag=None,
                noisy_bvp=None, mode='finetune', return_features=False):
      
        if mode == 'finetune':
            if face_roi is None or x_real is None:
                raise ValueError("finetune mode requires face_roi, x_real, x_imag")

            # Dual-path feature extraction
            # Face path: per-frame spatial encoding (skin tone change/micro motion), output aligned with the signal path timeline
            sp_feat = self.frame_stem(face_roi)           # (B,T,D)
            sig_real = self.stem_real(x_real)              # (B,T,D)
            sig_imag = self.stem_imag(x_imag)              # (B,T,D)

            # Gated fusion: each timestep the network decides whether to trust spatial or signal features;
            # real and imaginary paths use separate fusion modules, keeping the two complex paths independent
            xr = self.fuse_real(sp_feat, sig_real)         # (B,T,D)
            xi = self.fuse_imag(sp_feat, sig_imag)         # (B,T,D)
            # LayerNorm normalizes the SSM input scale, so large values cannot saturate the state or destabilize the scan
            xr = self.fuse_norm_real(xr)                    # COB SSM stability
            xi = self.fuse_norm_imag(xi)

            # GRL features from fusion (pre-SSM): most subject-dependent
            # Pooled features after fusion, before SSM: not yet "cleaned" by the pulse task, identity info is strongest,
            # so the discriminator has a harder job → forces the backbone to learn identity-decoupled representations
            features = xr.mean(dim=1) if return_features else None

        elif mode == 'denoise':
            if noisy_bvp is None:
                raise ValueError("denoise mode requires noisy_bvp input")
            if noisy_bvp.dim() == 2:
                noisy_bvp = noisy_bvp.unsqueeze(-1)         # (B,L) → (B,L,1)

            features = None  # will be set after SSM if return_features
            xr = self.denoise_proj(noisy_bvp)               # (B,L,D)
            # Imaginary from gradient (approximate Hilbert)
            # Central difference ≈ time derivative, which multiplies by iω in the frequency domain, i.e. a 90° phase shift,
            # so the imaginary part of the analytic signal is approximated from the real signal (cheap Hilbert substitute),
            # letting the SSM do complex rotation modeling in denoise mode too
            pad = F.pad(xr, (0, 0, 1, 1), mode='replicate')
            xi = (pad[:, 2:, :] - pad[:, :-2, :]) * 0.5   # (B,L,D)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Core SSM
        # Blocks run in series; xr/xi evolve together as the two parts of the complex state (joint real/imag math inside each block)
        for block in self.ssm_blocks:
            xr, xi = block(xr, xi)

        # Final FDF
        xr = self.final_fdf_real(xr)
        xi = self.final_fdf_imag(xi)

        # Features for GRL
        # denoise mode produced no features above, fall back to the mean of the SSM output
        if return_features and features is None:
            features = xr.mean(dim=1)                      # (B,D) — fallback

        # BVP prediction
        # Concat real+imag features into 2D dims, normalize, then linearly squeeze back to a single-channel waveform correction
        out_cat = torch.cat([xr, xi], dim=-1)              # (B,T,2D)
        out_cat = self.output_norm(out_cat)
        out_cat = self.output_dropout(out_cat)
        residual = self.fc_out(out_cat).squeeze(-1)        # (B,T) SSM refinement residual

        # Residual connection: output = input signal + SSM refinement residual
        # finetune mode input real=CHROM, so the model cannot be mathematically worse than the CHROM/POS FFT bound
        # NO_RESIDUAL=1 ablation: drop the residual, output the pure SSM signal
        # Shape: x_real (B,T,1) squeezes to (B,T) and adds pointwise to residual (B,T)
        if mode == 'finetune':
            if os.environ.get("NO_RESIDUAL", "0") == "1":
                bvp_pred = residual                             # (B,T) ablation: w/o residual connection
            else:
                bvp_pred = x_real.squeeze(-1) + residual        # (B,T)
        else:
            bvp_pred = noisy_bvp.squeeze(-1) + residual    # (B,T)

        if mode == 'denoise':
            if return_features:
                return bvp_pred, features
            return bvp_pred

        # HR prediction (finetune mode only)
        # Regress BPM from the real-path features only; imaginary info already joins via the BVP output, this head is auxiliary supervision
        hr_pred = self.hr_head(xr)                         # (B,)

        if return_features:
            return bvp_pred, hr_pred, features
        return bvp_pred, hr_pred



# Factory functions
def create_model(d_model=256, seq_len=300, n_ssm_blocks=2,
                 roi_size=32, dropout=0.15, fs=30.0, use_fdf=True):
   
    return RSSM(
        d_model=d_model, seq_len=seq_len, n_ssm_blocks=n_ssm_blocks,
        roi_size=roi_size, dropout=dropout, fs=fs, use_fdf=use_fdf,
    )


def create_discriminator(d_model=256, num_subjects=34, dropout=0.3):
   
    return SubjectDiscriminator(d_model=d_model, num_subjects=num_subjects,
                                dropout=dropout)
