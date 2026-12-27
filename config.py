from pathlib import Path
import os, torch


PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = Path(os.environ.get("RPPG_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))


COMMON_CONFIG = {
    # Device: GPU when CUDA is available, otherwise CPU, so it also runs without a GPU
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    # 30 Hz sample rate: all three datasets are 30fps video, frame rate equals waveform
    # sample rate, which sets the FFT frequency axis and makes 300 frames = 10 s
    "FS": 30.0,
    # 300 frames = 10 s @30fps: covers about 7~30 cardiac cycles,
    # resolves 42~180bpm HR while keeping memory and window count in check
    "SEQ_LEN": 300,
    # SSM hidden dim 256: trade-off between capacity and memory/speed, enough for tens of subjects
    "D_MODEL": 256,
    # 2 stacked SSM blocks: two layers model 10 s sequences, deeper stacks overfit small data
    "N_SSM_BLOCKS": 2,
    # Global seed: fixes split/init/augmentation so runs are reproducible
    "SEED": 42
}

# Dataset -> global subject id mapping (used by cross-domain experiments)
# The three datasets occupy disjoint intervals in one global namespace, so subjects
# from different datasets are never treated as the same person (UBFC 1–49 / MMPD 51–83 / PURE 101–110)
DATASET_SUBJECTS = {
    "UBFC": list(range(1, 50)),
    "MMPD": list(range(51, 84)),
    "PURE": list(range(101, 111)),
}

# Main experiment: three-dataset joint training, subject-independent split (train 62 / val 12 / test 18)
# Caveat: the line above describes the merged three-dataset split size (62/12/18);
# the code below only takes contiguous UBFC global ids, i.e. 34 / 5 / 10 subjects.
# Code is authoritative; update both places when changing the split.
TRAIN_SUBJECTS = tuple(
    list(range(1, 35))          # train: UBFC id 1–34
)
VAL_SUBJECTS = tuple(
    list(range(35, 40))         # val: UBFC id 35–39
)
TEST_SUBJECTS = tuple(
    list(range(40, 50))         # test: UBFC id 40–49 (disjoint from train/val)
)

# Stage 2 (finetune) hyperparams
# Finetune HR regression on top of the Stage 1 backbone using target-dataset face ROI + CHROM/POS signals.
TRAIN_CONFIG = {
    # Preprocessing cache root: face ROI, CHROM/POS signals and BVP/HR labels are written offline,
    # training only reads the cache, avoiding per-step video decoding (key for throughput)
    # Cache root: override with env var RPPG_DATA_ROOT;
    # defaults to ~/rppg_datasets/combined, place datasets per the README layout
    "DATASET_ROOT": os.environ.get(
        "RPPG_DATA_ROOT", os.path.expanduser("~/rppg_datasets/combined")
    ),
    # Batch size 16: memory for 10 s windows stays manageable, gradient accumulation can emulate a larger batch
    "BATCH_SIZE": 16,
    # Finetune lr 1e-4: one order below pretrain, avoids wiping the pretrained temporal prior
    "LEARNING_RATE": 1e-4,
    # AdamW decoupled weight decay 5e-3: strong regularization for tens-of-subjects data, curbs overfitting
    "WEIGHT_DECAY": 5e-3,
    # 300 epochs: small data converges slowly and includes warmup, best-checkpoint handles the tail
    "EPOCHS": 300,
    # Train window step (frames): SEQ_LEN=300, step 10 → adjacent windows overlap 290 frames;
    # smaller step → more windows and denser coverage, but slower per epoch
    "TRAIN_STEP": 10,
    # Val window step (frames): equal to window length means no overlap, fewer and faster windows;
    # smaller values give more val windows and steadier metrics, but are much slower
    "VAL_STEP": 300,
    # DataLoader workers 4: parallel cache reads, keeps the GPU fed
    "NUM_WORKERS": 4,
    # AMP: off. rFFT/complex SSM is numerically unstable in FP16,
    # and sequences are short, so FP32 cost is acceptable
    "AMP": False,
    # Grad-norm clip 0.5: kills occasional large gradients, prevents the SSM recurrence from blowing up to NaN
    "GRAD_CLIP": 0.5,
    "WAVE_LOSS_W": 2.0,       # negPearson waveform supervision (SOTA standard, dominant)
    "BPM_LOSS_W": 0.0,        # numeric HR supervision removed: softmax-argmax temperature mismatches FFT peak picking, caused eval artifacts
    "FREQ_LOSS_W": 3.0,       # spectral magnitude supervision (forces output peaks onto BVP peaks)
    "HR_HEAD_LOSS_W": 0.0,    # direct HR regression (auxiliary, off)
    # Curriculum learning: sequence lengths per stage. Only 300 here, i.e. no length curriculum
    "CURRICULUM_SEQ_LENS": [300],
    # Curriculum learning: epochs per length stage, one-to-one with the line above
    "CURRICULUM_EPOCHS": [300],
    # Train/val/test subject ids (subject-independent split, defined at the top of this file)
    "TRAIN_SUBJECTS": TRAIN_SUBJECTS,
    "VAL_SUBJECTS": VAL_SUBJECTS,
    "TEST_SUBJECTS": TEST_SUBJECTS,
    # GRL disabled (with only 22 MMPD subjects it deletes HR information, harmful after 30 epochs)
    "ADV_LOSS_W": 0.0,
    # Epochs for the GRL weight to ramp linearly from 0 to GRL_ALPHA_MAX;
    # GRL is disabled, so this value has no effect
    "GRL_WARMUP_EPOCHS": 30,
    # GRL adversarial strength cap: 0.0 fully disables domain adversarial training
    "GRL_ALPHA_MAX": 0.0,
    # Dropout 0.40: strong regularization on small data, applied to encoder and output layers
    "DROPOUT": 0.40,
    # Input amplitude random scale ±10%: mimics signal strength drift from skin tone/lighting/camera gain
    "INPUT_AUG_SCALE": 0.10,
    # Input Gaussian noise std 0.01: light noise for robustness
    "INPUT_AUG_NOISE": 0.01,
    # Face ROI brightness jitter ±0.4: mimics ambient light changes
    "FACE_AUG_BRIGHTNESS": 0.4,
    # Face ROI contrast jitter ±0.4: mimics camera auto-exposure/imaging differences
    "FACE_AUG_CONTRAST": 0.4,
    # Whether to apply spectral augmentation to BVP (perturb amplitude/phase inside the HR band) for waveform variety
    "BVP_SPECTRAL_AUG": True,
    # Spectral augmentation noise strength 0.08 (relative amplitude)
    "BVP_SPECTRAL_NOISE": 0.08,
    "OUTBAND_LOSS_W": 0.3,       # out-of-band energy physical constraint (PINN-style regularizer, output spectrum should stay in HR band)
    "LR_WARMUP_EPOCHS": 5,       # warmup epochs (better generalization on small data)
    # Spatio-temporal feature time alignment switch: off (keeps baseline behavior)
    "ENABLE_TIME_ALIGNMENT": False,
    "USE_BVP_DERIVED_HR_LABEL": True,   # median of the official HR column (removes ~3.25BPM FFT quantization noise)
    # Enable sample quality filtering: low-quality windows are dropped, raising label SNR
    "ENABLE_QUALITY_FILTER": True,
    # Filter threshold 1: min ratio of valid HR frames in a window, below 0.60 dropped
    "MIN_VALID_HR_RATIO": 0.60,
    # Filter threshold 2: min share of BVP energy inside the HR band, below 0.20 means the band does not dominate
    "MIN_BVP_BAND_ENERGY_RATIO": 0.20,
    # Filter threshold 3: min ratio of main to second spectral peak, below 0.12 means multi-peak, HR unreliable
    "MIN_BVP_PEAK_RATIO": 0.12,
    # Filter threshold 4: min face RGB std, too low means near-uniform/overexposed, poor SNR
    "MIN_RGB_STD": 0.30,
    # Face ROI size (px): 32×32 keeps skin pulsation while cutting compute a lot
    "FACE_ROI_SIZE": 32,
    "CACHE_VERSION": "cardio_v5_bvphr",       # v4: official HR labels + multi-dataset
}

# Pretrain (Stage 1) config
# Stage 1 (pretrain) hyperparams
# (unlike Stage 2: trains the backbone from random init to learn the noisy BVP → clean BVP map)
# Trains SSM backbone denoising with simulated noise pairs + GT BVP, see pretrain.py.
PRETRAIN_CONFIG = {
    # Batch size 8: pretrain input is 1D waveforms, small batches already saturate throughput
    "BATCH_SIZE": 8,
    # 100 pretrain epochs: large synthetic set (~72K pairs), 100 epochs is enough to converge
    "EPOCHS": 100,
    # Pretrain lr 2e-4: training from random init tolerates a higher lr than finetune, still conservative
    "LEARNING_RATE": 2e-4,
    # Weight decay 1e-4: light regularization, let the backbone learn the denoising map first
    "WEIGHT_DECAY": 1e-4,
    # AMP off: same as finetune, rFFT/complex ops are unstable in FP16
    "AMP": False,
    # Grad clip 1.0: looser than finetune, reconstruction losses have a different gradient scale
    "GRAD_CLIP": 1.0,
    # BVP waveform cache dir: reads pre-extracted GT BVP, avoids re-decoding video
    "BVP_CACHE_DIR": str(OUTPUT_DIR / "bvp_cache"),
    # Pretrain weight save path (train optionally loads it after Stage 1)
    "PRETRAIN_SAVE_PATH": str(OUTPUT_DIR / "pretrain_stage1.pth"),
    # Probability of applying each physiological noise type: sensor=1.0 always applied (most basic),
    # the rest are sampled to cover different degradation levels
    "NOISE_PROBS": {
        "motion": 0.9,
        "illumination": 0.8,
        "sensor": 1.0,
        "compression": 0.6,
        "emi": 0.5,
        "dropout": 0.4,
    },
}

# Inference/deployment hyperparams
INFER_CONFIG = {
    # Inference weight path (final model after Stage 2 finetune)
    "MODEL_PATH": str(OUTPUT_DIR / "rssm_best.pth"),
    # Face-lost tolerance frames: only 30 consecutive frames (~1 s) without a face count as lost
    "MAX_FACE_LOST_FRAMES": 30,
    # Face box smoothing 0.15: exponential moving average, smaller is smoother but lags more, suppresses jitter
    "FACE_TRACKING_SMOOTH": 0.15,
    # Face detect interval (frames): detect every 2 frames, track in between, saves compute
    "FACE_DETECT_INTERVAL": 2,
    # Enable skin mask: drops background/non-skin pixels, raises ROI SNR
    "ENABLE_SKIN_MASK": True,
    # Enable debug overlay (face box/waveform), off by default
    "ENABLE_DEBUG_OVERLAY": False,
    # Kalman process noise Q: larger trusts new observations, faster response but jittery
    "KALMAN_Q_HR": 0.02,
    # Kalman measurement noise R: larger is smoother, suppresses measurement jitter but lags more
    "KALMAN_R_HR": 0.05,
    # Valid HR range for inference output (bpm), values outside are clipped
    "HR_RANGE": (40, 180),
}

# Physiological band definitions
PHYSIO_CONFIG = {
    # HR band 0.7–3.0 Hz ⇔ 42–180 bpm: covers adult resting to exercise HR,
    # and is the band used by FFT peak picking and the in-band/out-of-band loss terms
    "HR_BAND": (0.7, 3.0),
    # Respiration band 0.1–0.5 Hz ⇔ 6–30 breaths/min: for respiration leakage analysis (reference only here)
    "RR_BAND": (0.1, 0.5),
}
