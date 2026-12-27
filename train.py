import os
import math
import random
import logging
import platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from contextlib import nullcontext

from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader

from config import COMMON_CONFIG, TRAIN_CONFIG, PHYSIO_CONFIG
from data_loader import TitanrPPGDataset
from rssm import RSSM, SubjectDiscriminator, grad_reverse
from utils import DifferentiablePhysioExtractor



def get_num_workers(requested):
   
    if requested is None or requested <= 0: return 0
    safe = min(int(requested), os.cpu_count() or 1)
    return min(safe, 4) if platform.system().lower() == "windows" else safe


def set_seed(seed=42):
    
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_autocast_context(device, enabled):
    
    if not enabled: return nullcontext()
    dt = device.type if hasattr(device, 'type') else str(device)
    try:
        return torch.amp.autocast(device_type=dt, enabled=True)
    except Exception:
        if dt == "cuda":
            try: return torch.cuda.amp.autocast(enabled=True)
            except: pass
    return nullcontext()


def create_grad_scaler(enabled):
    
    try: return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        class D:  # noqa
            def scale(self, l): return l
            def unscale_(self, o): pass
            def step(self, o): o.step()
            def update(self): pass
        return D()



def pearson_loss(pred, target):
    
    pred, target = pred.view(pred.shape[0], -1), target.view(target.shape[0], -1)
    # fp32 computation for numerical safety
    pred_f, target_f = pred.float(), target.float()
    pm, tm = pred_f.mean(1, keepdim=True), target_f.mean(1, keepdim=True)
    pd, td = pred_f - pm, target_f - tm
    num = (pd * td).sum(1)
    den = torch.sqrt((pd**2).sum(1) + 1e-6) * torch.sqrt((td**2).sum(1) + 1e-6)
    return (1.0 - (num / den).mean()).to(pred.dtype)


def masked_frequency_loss(pred, target, fs=30.0, fmin=0.7, fmax=3.0):
   
    orig = pred.dtype
    if orig != torch.float32: pred, target = pred.float(), target.float()
    pf = torch.abs(torch.fft.rfft(pred, dim=1))
    tf = torch.abs(torch.fft.rfft(target, dim=1))
    n = pred.shape[1]
    # rfftfreq: bin k sits at k*fs/n; mask keeps only the bins inside the cardiac band
    freqs = torch.fft.rfftfreq(n, d=1.0/fs).to(pred.device)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if mask.any():
        # in-band normalization: divide by in-band energy to drop amplitude scale, compare shape only
        pb = pf[:, mask] / (pf[:, mask].sum(1, keepdim=True) + 1e-8)
        tb = tf[:, mask] / (tf[:, mask].sum(1, keepdim=True) + 1e-8)
        return F.l1_loss(pb, tb)
    return torch.tensor(0.0, device=pred.device)


def out_of_band_energy_loss(pred, fs=30.0, fmin=0.7, fmax=3.0):
    
    orig = pred.dtype
    if orig != torch.float32:
        pred = pred.float()
    pf = torch.abs(torch.fft.rfft(pred, dim=1))
    n = pred.shape[1]
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs).to(pred.device)
    mask = (freqs >= fmin) & (freqs <= fmax)
    total = pf.sum(1) + 1e-8   # total energy over all bins (eps guards constant samples)
    band = pf[:, mask].sum(1)  # energy inside the cardiac band
    return (1.0 - band / total).mean()


def robust_bpm_loss(pred_hr, target_hr, beta=3.0):
    
    return F.smooth_l1_loss(pred_hr.view(-1), target_hr.view(-1), beta=beta)


def input_augmentation(x_real, x_imag, scale=0.10, noise_std=0.01):
   
    B, device = x_real.shape[0], x_real.device
    # s ∈ [1-scale, 1+scale], shape [B,1,1] so batch elements share one factor
    s = 1.0 + (torch.rand(B, 1, 1, device=device) * 2 - 1) * scale
    return (x_real * s + torch.randn_like(x_real) * noise_std,
            x_imag * s + torch.randn_like(x_imag) * noise_std)


def face_roi_augmentation(face_roi, brightness=0.2, contrast=0.2, noise=0.06):
    
    B, T, H, W, C = face_roi.shape
    d = face_roi.device
    a = face_roi.clone()
    if brightness > 0:
        # brightness: add one per-sample [B] offset to the whole frame, 5D shape so it broadcasts
        a = a + (torch.rand(B, 1, 1, 1, 1, device=d) * 2 - 1) * brightness
    if contrast > 0:
        # contrast: first take the per-sample global mean m over T/H/W/C, then scale around it
        m = a.mean(dim=(-3, -2, -1), keepdim=True)
        a = m + (1.0 + (torch.rand(B, 1, 1, 1, 1, device=d) * 2 - 1) * contrast) * (a - m)
    if noise > 0:
        a = a + torch.randn_like(a) * noise
    return torch.clamp(a, 0.0, 1.0)


def bvp_spectral_augmentation(target_bvp, fs=30.0, noise_std=0.08, hr_band=(0.7, 3.0)):
    
    B, L = target_bvp.shape
    d = target_bvp.device
    tf = torch.fft.rfft(target_bvp.float(), dim=1)   # fp32 for the FFT to keep coefficient precision
    nf = tf.shape[1]
    freqs = torch.fft.rfftfreq(L, d=1.0/fs).to(d)
    # nm = noise mask: two segments, (0.1, 0.7) Hz and (3.0, 10.0) Hz, cardiac band excluded
    nm = ((freqs >= 0.1) & (freqs <= hr_band[0])) | ((freqs >= hr_band[1]) & (freqs <= 10.0))
    if nm.any():
        n = torch.randn(B, nf, device=d) * noise_std * nm.float().unsqueeze(0)
        tf = tf + n
    return torch.fft.irfft(tf, n=L, dim=1).to(target_bvp.dtype)


def get_curriculum_seq_len(epoch, seq_lens, epoch_boundaries):
    
    if seq_lens is None or epoch_boundaries is None: return None
    for cl, ce in zip(seq_lens, epoch_boundaries):
        if epoch <= ce: return cl
    return seq_lens[-1]




def load_pretrained_backbone(model, ckpt_path, device):
   
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("model_state_dict", ckpt)   # accept both checkpoint formats
    ms = model.state_dict()
    prefix_list = ["ssm_blocks", "final_fdf", "output_norm", "output_dropout", "fc_out"]
    loaded = 0
    for k in sd:
        # overwrite only when the key belongs to a transferable module and the shape matches
        if any(k.startswith(p) for p in prefix_list):
            if k in ms and sd[k].shape == ms[k].shape:
                ms[k] = sd[k]; loaded += 1
    model.load_state_dict(ms)
    logging.info(f"Pretrained: {loaded} parameters (FaceStem/TemporalStem/HR-Head re-init)")




def train_model(train_subjects=None, val_subjects=None, out_dir=None, tag=None):
   
    # seed first: dataset windowing and DataLoader shuffle both rely on the global RNG
    set_seed(COMMON_CONFIG.get("SEED", 42))
    project_dir = out_dir if out_dir else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(project_dir, exist_ok=True)

    base = f"rssm_{tag}" if tag else "rssm"
    log_path = os.path.join(project_dir, f"{base}_train.log")
    best_path = os.path.join(project_dir, f"{base}_best.pth")
    final_path = os.path.join(project_dir, f"{base}_final.pth")
    resume_path = os.path.join(project_dir, f"{base}_resume.pth")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                  logging.StreamHandler()],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"RSSM Finetuning | Device: {device}")

    # Config
    # every hyperparameter comes from config.py, so train and eval scripts share one definition
    seq_len = COMMON_CONFIG["SEQ_LEN"]            # default window length (frames = seconds × FS)
    d_model = COMMON_CONFIG["D_MODEL"]            # feature channel width
    n_ssm_blocks = COMMON_CONFIG.get("N_SSM_BLOCKS", 2)
    fs = COMMON_CONFIG["FS"]                      # sample rate (Hz), sets the frequency resolution
    dataset_root = TRAIN_CONFIG["DATASET_ROOT"]
    batch_size = TRAIN_CONFIG["BATCH_SIZE"]
    lr = TRAIN_CONFIG["LEARNING_RATE"]
    weight_decay = TRAIN_CONFIG["WEIGHT_DECAY"]
    epochs = TRAIN_CONFIG["EPOCHS"]
    train_step = TRAIN_CONFIG["TRAIN_STEP"]       # train split sliding-window stride (frames)
    val_step = TRAIN_CONFIG["VAL_STEP"]           # validation stride, usually larger to cut overlap
    num_workers = get_num_workers(TRAIN_CONFIG.get("NUM_WORKERS", 4))
    use_amp = TRAIN_CONFIG["AMP"]
    grad_clip = TRAIN_CONFIG.get("GRAD_CLIP", 1.0)  # grad-norm clip threshold, stops SSM long-sequence blowup
    dropout = TRAIN_CONFIG.get("DROPOUT", 0.15)
    roi_size = TRAIN_CONFIG.get("FACE_ROI_SIZE", 32)

    # Subjects (override to go from non-static to static)
    if train_subjects is None:
        train_subjects = TRAIN_CONFIG["TRAIN_SUBJECTS"]
    if val_subjects is None:
        val_subjects = TRAIN_CONFIG["VAL_SUBJECTS"]

    # Adversarial
    # GRL subject-adversarial hyperparameters: adv_loss_w weights the adversarial loss (kept
    # small so it cannot break the main task); alpha is 0 during warmup, then ramps to grl_alpha_max.
    adv_loss_w = TRAIN_CONFIG.get("ADV_LOSS_W", 0.05)
    grl_warmup = TRAIN_CONFIG.get("GRL_WARMUP_EPOCHS", 80)
    grl_alpha_max = TRAIN_CONFIG.get("GRL_ALPHA_MAX", 0.3)

    # Augmentation
    ia_s = TRAIN_CONFIG.get("INPUT_AUG_SCALE", 0.10)      # signal amplitude scaling range
    ia_n = TRAIN_CONFIG.get("INPUT_AUG_NOISE", 0.01)      # signal noise level
    fa_b = TRAIN_CONFIG.get("FACE_AUG_BRIGHTNESS", 0.2)   # face brightness jitter
    fa_c = TRAIN_CONFIG.get("FACE_AUG_CONTRAST", 0.2)     # face contrast jitter
    bvp_aug = TRAIN_CONFIG.get("BVP_SPECTRAL_AUG", True)  # enable spectral augmentation of the label
    bvp_noise = TRAIN_CONFIG.get("BVP_SPECTRAL_NOISE", 0.08)
    outband_w = TRAIN_CONFIG.get("OUTBAND_LOSS_W", 0.3)   # weight of the out-of-band energy prior
    lr_warmup = TRAIN_CONFIG.get("LR_WARMUP_EPOCHS", 5)    # warmup epochs
    accum_steps = max(1, int(TRAIN_CONFIG.get("GRAD_ACCUM", 1)))  # grad accumulation: larger effective batch, same memory

    # Curriculum
    curr_lens = TRAIN_CONFIG.get("CURRICULUM_SEQ_LENS", [100, 200, 300])
    curr_eps = TRAIN_CONFIG.get("CURRICULUM_EPOCHS", [80, 160, 300])

    # HR labels
    use_bvp_hr = TRAIN_CONFIG.get("USE_BVP_DERIVED_HR_LABEL", True)

    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset not found: {dataset_root}")

    # Datasets
    # Train and val are split by subject (subject-independent), so nobody sits on both sides,
    # which is what makes validation MAE a real cross-subject number (the paper's core metric).
    train_ds = TitanrPPGDataset(root_dir=dataset_root, seq_len=seq_len, step=train_step,
                                subject_ids=train_subjects, split_name="train")
    val_ds = TitanrPPGDataset(root_dir=dataset_root, seq_len=seq_len, step=val_step,
                              subject_ids=val_subjects, split_name="val")

    if len(train_ds) == 0: raise RuntimeError("Empty train dataset!")
    if len(val_ds) == 0: raise RuntimeError(f"Empty val dataset (subjects={val_subjects})!")

    logging.info(f"Train: {len(train_ds)} samples, subjects {train_subjects}")
    logging.info(f"Val:   {len(val_ds)} samples, subjects {val_subjects}")
    logging.info(f"HR labels: {'BVP-derived (SOTA-comparable)' if use_bvp_hr else 'ECG gold-standard'}")
    logging.info(f"d={d_model} blocks={n_ssm_blocks} B={batch_size} "
                 f"dropout={dropout} wd={weight_decay}")
    # random SSM init + curriculum
    logging.info(f"random init + curriculum ({curr_lens} @ {curr_eps})")
    logging.info(f"GRL: warmup={grl_warmup} adv_w={adv_loss_w} alpha_max={grl_alpha_max}")

    # train split shuffle=True + drop_last=True:
    #   shuffle breaks the sample order to avoid batch distribution shift; drop_last drops the
    #   partial tail batch so every batch has a fixed shape (SSM/BN prefer it, and the accumulation
    #   step arithmetic stays exact).
    # pin_memory=True pins CPU pages so the GPU copy is async and throughput goes up.
    # validation split num_workers=0: sequential loading is enough, saves process overhead and
    # avoids memory / handle jitter during validation.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    # Model
    model = RSSM(d_model=d_model, seq_len=seq_len, n_ssm_blocks=n_ssm_blocks,
                      roi_size=roi_size, dropout=dropout, fs=fs, use_fdf=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logging.info(f"Params: {n_params:.2f}M (random init)")

    # PRETRAIN_FULL: load full weights from an existing checkpoint as init (transfer finetuning, includes FrameStem)
    # strict=False here: missing / unexpected keys are allowed because module names can differ
    # between checkpoint sources; the miss/unexp counts are logged to confirm the transfer went as expected.
    pretrain_full = os.environ.get("PRETRAIN_FULL", "")
    if pretrain_full:
        if os.path.exists(pretrain_full):
            ck = torch.load(pretrain_full, map_location=device)
            sd = ck.get("model_state_dict", ck)
            miss, unexp = model.load_state_dict(sd, strict=False)
            logging.info(f"PRETRAIN_FULL: {os.path.basename(pretrain_full)} | missing={len(miss)} unexpected={len(unexp)}")
            # RANDOM_A=1: re-initialize the SSM state matrix A randomly, for the no-COB ablation (no HR prior).
            # Unset by default, keeping the oscillators initialized on the cardiac band from config (the full model).
            if os.environ.get("RANDOM_A", "0") == "1":
                for _blk in model.ssm_blocks:
                    _blk._init_A_params()
                logging.info("PRETRAIN_FULL + RANDOM_A=1: A re-initialized randomly (COB prior removed)")
        else:
            logging.warning(f"PRETRAIN_FULL path not found: {pretrain_full}")

    # torch.compile (skip on Windows - no Triton)
    # Windows has no Triton backend, so compiling always fails there; skip via os.name.
    # Also require compute capability >= 7 (Volta and up), otherwise stay in eager mode.
    if os.name != 'nt':
        try:
            if hasattr(torch, 'compile') and device.type == "cuda":
                cc = torch.cuda.get_device_capability(0)
                if cc[0] >= 7 and torch.cuda.is_available():
                    model = torch.compile(model, mode="reduce-overhead")
                    logging.info(f"torch.compile enabled (CC={cc[0]}.{cc[1]})")
        except Exception:
            logging.info("torch.compile skipped")

    # Discriminator
    # Subject discriminator: takes model features (d_model), outputs num_subj classes.
    # It competes with the backbone through GRL: the discriminator tries to name the subject,
    # the backbone tries to make features anonymous. That strips identity information and improves
    # cross-subject generalization. The discriminator runs at half the backbone LR so it cannot overpower it.
    num_subj = len(train_subjects)
    discriminator = SubjectDiscriminator(d_model=d_model, num_subjects=num_subj).to(device)

    # Optimizers
    # AdamW: Adam with decoupled weight decay, the usual default for Transformer/SSM models;
    # there is only one param group, so weight_decay hits the non-bias params (AdamW's own rule).
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    disc_optimizer = optim.AdamW(discriminator.parameters(), lr=lr * 0.5, weight_decay=weight_decay)
    # warmup + cosine decay (better generalization on small data: warm up gently, decay late)
    # _lr_lambda returns a multiplier in [0, 1] that LambdaLR applies to base_lr:
    #   the first lr_warmup epochs ramp linearly to 1 (large early grads would wreck the random backbone);
    #   after that a cosine curve drops from 1 to 0, so params settle into a local optimum at the end.
    def _lr_lambda(ep):
        if ep < lr_warmup:
            return (ep + 1) / max(1, lr_warmup)
        prog = (ep - lr_warmup) / max(1, epochs - lr_warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    disc_scheduler = LambdaLR(disc_optimizer, lr_lambda=_lr_lambda)

    # AMP is CUDA-only: torch CPU autocast(bfloat16) support is limited, and this work targets GPU.
    # Model and discriminator each get an independent GradScaler; their gradient scales differ, so
    # separate scaling keeps them from interfering.
    amp_ok = bool(use_amp and device.type == "cuda")
    scaler = create_grad_scaler(amp_ok)
    disc_scaler = create_grad_scaler(amp_ok)

    # Differentiable physiology extractor: BVP waveform in, soft argmax in the frequency domain out,
    # giving a differentiable BPM so HR error backpropagates into the waveform generator (not only
    # through non-differentiable peak picking).
    extractor = DifferentiablePhysioExtractor(fs=fs).to(device)

    # Loss weights
    # Per-term weights: waveform (Pearson) and BPM regression dominate (2.0/3.0), spectral shape 1.5,
    # direct HR Head regression 3.0; out-of-band energy penalty 0.3 (outband_w above), adversarial 0.05.
    # These are empirical: main terms large, regularizers / auxiliaries small, so optimization is
    # driven by lowering HR error.
    w_wave = TRAIN_CONFIG.get("WAVE_LOSS_W", 2.0)
    w_bpm = TRAIN_CONFIG.get("BPM_LOSS_W", 3.0)
    w_freq = TRAIN_CONFIG.get("FREQ_LOSS_W", 1.5)
    w_hh = TRAIN_CONFIG.get("HR_HEAD_LOSS_W", 3.0)

    # Resume
    # Resume: restore model / discriminator / optimizer / scheduler / AMP scaler state and continue the epoch counter.
    # Key point: torch.load(..., weights_only=False) is a known fix.
    #   PyTorch>=2.6 defaults to weights_only=True, which only accepts plain tensors and safe types;
    #   our resume files hold numpy scalars (best_val_mae and friends), which get rejected as unsafe.
    #   The file is a local training artifact from a trusted source, so weights_only is disabled
    #   explicitly (not a security downgrade, just a needed compatibility setting for the old format).
    best_val_mae = float("inf")
    start_epoch = 1
    if os.path.exists(resume_path):
        # PyTorch>=2.6 defaults to weights_only=True, which refuses old checkpoints with numpy scalars;
        # the resume file is a local training artifact, so disable it explicitly.
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        # strict=False for the model: Stage 2 may have added or renamed a few params mid-run
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        discriminator.load_state_dict(ckpt["discriminator_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        disc_optimizer.load_state_dict(ckpt["disc_optimizer_state_dict"])
        # scheduler type may have changed (Cosine -> Lambda warmup+cosine); rebuild the schedule on failure
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception:
            logging.warning("scheduler state incompatible, re-initializing LR schedule")
        try:
            disc_scheduler.load_state_dict(ckpt["disc_scheduler_state_dict"])
        except Exception:
            logging.warning("disc_scheduler state incompatible, re-initializing LR schedule")
        # restore the AMP scalers (losing them resets the scale to 1, which can be unstable for a few steps)
        if "scaler_state_dict" in ckpt: scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "disc_scaler_state_dict" in ckpt: disc_scaler.load_state_dict(ckpt["disc_scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1       # continue from the next epoch
        best_val_mae = ckpt.get("best_val_mae", float("inf"))  # keep the historical best so a better model is not overwritten
        logging.info(f"Resumed at epoch {start_epoch} (best={best_val_mae:.2f})")

    # Training
    autocast_ctx = get_autocast_context(device, amp_ok)
    nan_streak = 0   # consecutive NaNs: more than 50 in a row counts as a crash, stop on purpose

    # Pre-training diagnostic: verify forward pass produces finite values
    # Pre-flight: run one forward pass on a real batch and check the output is not NaN/Inf.
    # SSM recurrence has proven numerically touchier than CNNs: with a bad init or LR the very
    # first forward can diverge. Checking up front fails before epoch 0 instead of a few epochs in.
    with torch.no_grad():
        diag_batch = next(iter(train_loader))
        df = diag_batch['face_roi'][:2].to(device)    # 2 samples only, saves memory
        dxr = diag_batch['input_real'][:2].to(device)
        dxi = diag_batch['input_imag'][:2].to(device)
        model.eval()                                  # eval turns dropout off, deterministic output
        dbvp, dhr = model(face_roi=df, x_real=dxr, x_imag=dxi, mode='finetune')
        model.train()                                 # back to train mode right after the check
        dbvp_rng = f"[{dbvp.min().item():.3f}, {dbvp.max().item():.3f}]"
        dhr_rng = f"[{dhr.min().item():.3f}, {dhr.max().item():.3f}]"
        has_nan_diag = torch.isnan(dbvp).any() or torch.isnan(dhr).any()
        logging.info(f"Pre-flight check: BVP {dbvp_rng}, HR {dhr_rng}, NaN={has_nan_diag}")
        if has_nan_diag:
            logging.error("Model produces NaN on first forward pass — aborting.")
            return

    # Main training loop: one epoch at a time
    for epoch in range(start_epoch, epochs + 1):
        cur_seq_len = get_curriculum_seq_len(epoch, curr_lens, curr_eps)
        model.train(); discriminator.train()

        # GRL alpha schedule: 0 through warmup (no adversarial interference, learn plain BVP regression first);
        # then linear ramp to alpha_max=0.3 over 30% of the epochs and stay flat.
        # Why alpha instead of a fixed factor: the backward gradient is -alpha * dL_adv/dx, so a growing
        # alpha means the de-identification constraint gets stronger gradually, never crushing the main task early.
        grl_alpha = grl_alpha_max * min(1.0, (epoch - grl_warmup) / (epochs * 0.3)) if epoch > grl_warmup else 0.0

        ep_adv, ep_loss, nb = 0.0, 0.0, 0     # epoch adversarial accuracy / total loss / batches counted
        optimizer.zero_grad(); disc_optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            # Move the batch tensors to the GPU; data keys mean:
            #   face_roi   [B,T,H,W,C] face ROI frames
            #   input_real / input_imag [B,1,L] I/Q (real/imag) of the BGR signal branch
            #   target_bvp [B,L] ground truth blood volume pulse waveform
            #   target_hr  [B] ground truth HR (BPM, BVP-derived or ECG)
            #   subject_id [B] subject index for the adversarial discriminator
            face = batch['face_roi'].to(device)
            xr = batch['input_real'].to(device)
            xi = batch['input_imag'].to(device)
            t_bvp = batch['target_bvp'].to(device)
            t_hr = batch['target_hr'].to(device)
            subj = batch['subject_id'].to(device)

            # Curriculum: truncate to cur_seq_len frames for the current stage.
            # The last dim of face is channels, so only the time dim is cut (dim=1);
            # every modality must be cut in sync or face and BVP lose time alignment.
            if cur_seq_len:
                face = face[:, :cur_seq_len]; xr = xr[:, :cur_seq_len]
                xi = xi[:, :cur_seq_len]; t_bvp = t_bvp[:, :cur_seq_len]

            # Augmentation (each of the three branches separately):
            #   face: lighting / contrast / noise -> models appearance domain shift
            #   signal: amplitude scaling + noise -> models sensor gain drift
            #   BVP: out-of-band spectral noise only -> more robust, true HR untouched
            face_a = face_roi_augmentation(face, fa_b, fa_c, 0.06)
            xr_a, xi_a = input_augmentation(xr, xi, ia_s, ia_n)
            # FACE_ONLY mode: zero out the signal branch so the model learns from face_roi alone
            # check whether spatial cues are learnable on MMPD (diagnostic only, not a real experiment)
            if os.environ.get("FACE_ONLY", "0") == "1":
                xr_a = torch.zeros_like(xr_a)
                xi_a = torch.zeros_like(xi_a)
            # augment the label in the same way: only out-of-band bins move, the HR peak stays real
            t_bvp_a = bvp_spectral_augmentation(t_bvp, fs, bvp_noise) if bvp_aug else t_bvp

            # Forward
            # Forward under autocast: fp16 compute for speed and memory, losses go back to fp32 inside.
            # return_features=True also returns feat for the GRL adversarial branch.
            with autocast_ctx:
                bvp_p, hr_p, feat = model(face_roi=face_a, x_real=xr_a, x_imag=xi_a,
                                          mode='finetune', return_features=True)

                # Multi-objective loss (frequency + time domain + scalar)
                # 1) time-domain waveform shape: Pearson, amplitude-free, checks whether rhythm matches
                loss_wave = pearson_loss(bvp_p, t_bvp_a)
                # 2) in-band spectral shape: L1 on the normalized magnitude spectrum, checks peak position and sharpness
                loss_freq = masked_frequency_loss(bvp_p, t_bvp_a, fs=fs)
                # BPM supervision temperature: 0.05 by default; the bpm_supervision ablation uses 0.5 (saturation point, see notes)
                # 3) differentiable FFT HR: clamp to [-3,3] so extreme amplitudes never enter the FFT;
                #    temperature sets soft-argmax sharpness (smaller is closer to argmax, sparser gradients).
                hr_fft = extractor(torch.clamp(bvp_p, -3.0, 3.0),
                                   freq_range=PHYSIO_CONFIG["HR_BAND"],
                                   temperature=float(os.environ.get("BPM_TEMP", "0.05")))
                # MSE(hr_fft, t_hr) in BPM², makes the HR numeric error the main supervision signal
                loss_bpm = F.mse_loss(hr_fft, t_hr)
                # 4) direct HR Head regression: SmoothL1, complements the FFT path (end-to-end time domain)
                loss_head = robust_bpm_loss(hr_p, t_hr)

                # 5) GRL subject adversarial:
                #    grad_reverse is identity in forward and multiplies the gradient by -alpha in backward,
                #    so features update against "let the discriminator name the subject" -> no identity left.
                #    loss_adv trains the discriminator to classify; the backbone receives the negated gradient.
                if grl_alpha > 0:
                    adv_f = grad_reverse(feat, alpha=grl_alpha)
                    loss_adv = F.cross_entropy(discriminator(adv_f), subj)
                    # track the discriminator's "true" accuracy (no GRL) to check whether adversarial strength fits:
                    # persistently high means features still carry identity; near chance means de-identification works.
                    ep_adv += (discriminator(feat).argmax(1) == subj).float().mean().item()
                else:
                    loss_adv = torch.tensor(0.0, device=device)

                # Total loss: weighted sum of all terms (weights in w_wave/w_bpm/w_freq/w_hh/outband_w/adv_loss_w).
                # Spectral and out-of-band losses work together: one pulls energy into the band, the other pushes it out.
                total = (w_wave * loss_wave + w_bpm * loss_bpm +
                         w_freq * loss_freq + w_hh * loss_head +
                         outband_w * out_of_band_energy_loss(bvp_p, fs=fs) +
                         adv_loss_w * loss_adv)

            # NaN guard: skip this micro-batch so the accumulated gradients stay clean
            # If the total loss is NaN/Inf, skip the micro-batch and do not call backward,
            # so nothing dirty lands in the accumulated .grad; 50 in a row is treated as a crash.
            if torch.isnan(total) or torch.isinf(total):
                nan_streak += 1
                logging.warning(f"Epoch {epoch} B {nb}: NaN loss (streak={nan_streak})")
                if nan_streak > 50:
                    logging.error("Persistent NaN, stopping.")
                    return
                continue

            # Backward
            # scaler.scale: multiply the loss by the dynamic scale first so fp16 gradients do not underflow to 0;
            # total is a weighted sum of several terms, safely within fp32 range, so scaling it directly is fine.
            scaler.scale(total).backward()
            ep_loss += total.item(); nb += 1

            # Gradient accumulation: unscale/clip/step only every accum_steps micro-batches
            # (a larger effective batch size at no memory cost; BN stats still update per micro-batch, standard behavior)
            # Why: GPU memory cannot hold a big batch, yet small batches add gradient noise and long SSM
            # sequences are unstable; K accumulated steps update once with the mean gradient over K×batch_size,
            # only the optimizer step count drops (the scheduler is per epoch, so the LR curve is unaffected).
            # The last partial batch must still step, otherwise the tail gradients of the epoch are dropped.
            do_step = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
            if not do_step:
                continue

            # Gradient check + clip + optimizer step
            # unscale_ restores the true gradient scale (otherwise clipping and NaN checks run on scaled values, which is wrong)
            scaler.unscale_(optimizer)
            has_nan = False
            nan_params = []
            # check every param for NaN/Inf gradients; record the first 5 offending names for debugging
            for name, p in model.named_parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    has_nan = True
                    nan_params.append(name)
            if has_nan:
                nan_streak += 1
                if nan_streak <= 3:
                    logging.warning(f"Epoch {epoch} B {nb}: NaN grad (streak={nan_streak}) in: {nan_params[:5]}")
                else:
                    logging.warning(f"Epoch {epoch} B {nb}: NaN grad (streak={nan_streak})")
                if nan_streak > 50:
                    logging.error("Persistent NaN grad, stopping.")
                    return
                # drop the whole accumulation cycle: the accumulated gradients may be contaminated, zero them all
                optimizer.zero_grad(); disc_optimizer.zero_grad()   # drop the whole accumulation cycle
                scaler.update()   # let GradScaler lower the scale factor to ease later overflow
                continue
            nan_streak = 0

            # Grad-norm clipping: cap the L2 norm of all parameter gradients at grad_clip,
            # so one long-sequence sample with a huge gradient cannot fling the params away (SSM recurrence is touchy here).
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            # scaler.step skips updates with Inf/NaN gradients internally and adjusts the scale factor itself
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad()

            # Discriminator update (alternates with the backbone, own optimizer / scaler)
            if grl_alpha > 0:
                disc_optimizer.zero_grad()
                # feat.detach(): the discriminator must not backprop into the backbone, or it would fight
                # the negated GRL gradient; it should only see a snapshot of the current features.
                with torch.no_grad(): df = feat.detach()
                with autocast_ctx:
                    d_loss = F.cross_entropy(discriminator(df), subj)
                disc_scaler.scale(d_loss).backward()
                disc_scaler.unscale_(disc_optimizer)
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                disc_scaler.step(disc_optimizer); disc_scaler.update()

        # Epoch mean loss / mean adversarial accuracy, normalized by batches counted, so an all-NaN epoch cannot divide by zero
        avg_loss = ep_loss / max(nb, 1)
        avg_acc = ep_adv / max(nb, 1)
        # step the LR schedule once per epoch (LambdaLR is epoch-based)
        scheduler.step(); disc_scheduler.step()

        # Validation
        # eval mode turns dropout off, no_grad skips the graph to save memory and time.
        # Both HR paths are recorded: FFT extraction (the headline paper metric) and HR Head regression (reference).
        model.eval()
        val_errs = []   # per-sample |hr_fft - target| in BPM
        val_hp = []   # predicted HR via FFT extractor (paper metric)
        val_hh = []   # predicted HR via HR head
        val_ht = []   # target HR
        with torch.no_grad():
            for batch in val_loader:
                f = batch['face_roi'].to(device)
                xr = batch['input_real'].to(device)
                xi = batch['input_imag'].to(device)
                thr = batch['target_hr'].to(device)
                with autocast_ctx:
                    bp, hr_head = model(face_roi=f, x_real=xr, x_imag=xi, mode='finetune')
                    # same extractor as training to get BPM, temperature fixed at 0.05 for comparability
                    hp = extractor(torch.clamp(bp, -3.0, 3.0),
                                   freq_range=PHYSIO_CONFIG["HR_BAND"], temperature=0.05)
                    # validation never truncates the sequence: always the full seq_len, so metrics match deployment
                    val_errs.extend((hp - thr).abs().cpu().tolist())
                    val_hp.extend(hp.cpu().tolist())
                    val_hh.extend(hr_head.cpu().tolist())
                    val_ht.extend(thr.cpu().tolist())

        def _pearson(a, b):
            """Pearson correlation of two HR series (returns 0 for constants or too few samples, avoiding NaN)."""
            a = np.asarray(a, np.float32).flatten()
            b = np.asarray(b, np.float32).flatten()
            # correlation is undefined for zero std, log 0 so nan cannot poison later stats
            if len(a) < 2 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        # Three core validation metrics:
        #   val_mae        : mean absolute error of the FFT path (BPM), the only criterion for picking the best model;
        #   val_hr_pearson : correlation between FFT predictions and targets, tracks trend agreement;
        #   val_hh_*       : MAE/r of the HR Head path, shows whether end-to-end regression converges too.
        # Empty lists (empty val set / all NaN) fall back to 999 to avoid division by zero.
        val_mae = np.mean(val_errs) if val_errs else 999.0
        val_hr_pearson = _pearson(val_hp, val_ht)
        val_hh_mae = float(np.mean(np.abs(np.asarray(val_hh, np.float32).flatten() -
                                          np.asarray(val_ht, np.float32).flatten()))) if val_hh else 999.0
        val_hh_pearson = _pearson(val_hh, val_ht)

        log_msg = (f"Epoch {epoch:3d}/{epochs} | Len={cur_seq_len or seq_len} | Loss {avg_loss:.4f} "
                   f"| Val FFT {val_mae:.2f} | Val r(HR) {val_hr_pearson:.3f} "
                   f"| HH MAE {val_hh_mae:.2f} | HH r {val_hh_pearson:.3f}")
        if grl_alpha > 0: log_msg += f" | AdvAcc={avg_acc:.1%}"
        logging.info(log_msg)

        # Save the best model
        # Select by validation MAE only (never the test set, that leaks information); overwrite *_best.pth only
        # on a new best, so even if the run overfits later, the disk keeps the best-generalizing version.
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({"model_state_dict": model.state_dict()}, best_path)
            logging.info(f"   Best: {best_val_mae:.2f} BPM")

        # Overwrite the resume file every epoch: model / discriminator / optimizer / scheduler / scaler state
        # plus epoch and best_val_mae, so any interruption can resume losslessly.
        torch.save({"model_state_dict": model.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "disc_optimizer_state_dict": disc_optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "disc_scheduler_state_dict": disc_scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "disc_scaler_state_dict": disc_scaler.state_dict(),
                    "epoch": epoch, "best_val_mae": best_val_mae,
                    "cur_seq_len": cur_seq_len}, resume_path)

    # End of training: also save *_final.pth (weights of the last epoch) to inspect late convergence;
    # the paper reports *_best.pth (best validation MAE). Different purposes, do not mix them up.
    torch.save({"model_state_dict": model.state_dict()}, final_path)
    logging.info(f"Done. Best Val FFT: {best_val_mae:.2f} BPM")


if __name__ == "__main__":
    # running this script directly uses the default subject splits and output dir from config.py
    train_model()
