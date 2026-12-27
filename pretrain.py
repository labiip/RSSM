import os
import random
import logging
import platform
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from contextlib import nullcontext

from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config import COMMON_CONFIG, TRAIN_CONFIG
from data_loader import TitanrPPGDataset
from rssm import RSSM
from noise_simulator import PhysioNoiseSimulator


def set_seed(seed=42):
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_num_workers(requested):
    
    if requested is None or requested <= 0:
        return 0
    safe = min(int(requested), os.cpu_count() or 1)
    return min(safe, 4) if platform.system().lower() == "windows" else safe


def get_autocast_context(device, enabled):
   
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type if hasattr(device, 'type') else str(device), enabled=True)
    except Exception:
        if hasattr(torch.cuda, 'amp'):
            return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def create_grad_scaler(enabled):
    
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        class Dummy:
            def scale(self, loss): return loss
            def unscale_(self, opt): pass
            def step(self, opt): opt.step()
            def update(self): pass
        return Dummy()


def pearson_loss(pred, target):
    
    # Flatten to (B, N): the source may be (B,L) or (B,C,T), correlation is per sample
    pred, target = pred.view(pred.shape[0], -1), target.view(target.shape[0], -1)
    # After mean removal: numerator = covariance, denominator = product of stds; +1e-8 avoids div by zero
    pm, tm = pred.mean(1, keepdim=True), target.mean(1, keepdim=True)
    pd, td = pred - pm, target - tm
    num = (pd * td).sum(1)
    den = (pd ** 2).sum(1).sqrt() * (td ** 2).sum(1).sqrt() + 1e-8
    # 1-corr: higher correlation gives lower loss
    return 1.0 - (num / den).mean()


def cardiac_freq_loss(pred, target, fs=30.0, fmin=0.7, fmax=3.0):
   
    # Cast to FP32: rfft is numerically unstable at low precision
    p_f, t_f = pred.float(), target.float()
    # Magnitude spectrum only (phase ignored, avoids inflated loss when phases misalign)
    pf = torch.abs(torch.fft.rfft(p_f, dim=1))
    tf = torch.abs(torch.fft.rfft(t_f, dim=1))
    n = pred.shape[1]
    # rfftfreq builds a physical frequency axis matching the rfft output length
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs).to(pred.device)
    # Compare only bins inside the [fmin, fmax] HR band
    mask = (freqs >= fmin) & (freqs <= fmax)
    # Empty band (bad sample rate or params) returns 0 instead of raising and killing training
    return F.l1_loss(pf[:, mask], tf[:, mask]) if mask.any() else torch.tensor(0.0, device=pred.device)


class DenoisingCollator:

    def __init__(self, sim):
        """Args: sim — PhysioNoiseSimulator instance with noise probabilities configured."""
        self.sim = sim

    def __call__(self, batch):
        """Args: batch — sample list from the Dataset, each holding 'target_bvp'."""
        # Stack to (B, L); drop a trailing channel dim (B, L, 1) if present
        clean = torch.stack([item['target_bvp'] for item in batch])
        if clean.dim() == 3:
            clean = clean.squeeze(-1)
        # Synthesize noise pairs online: add motion/illumination/sensor/... noise by probability
        noisy = self.sim(clean)
        # Normalize each to unit variance: reconstruction target independent of input scale (+1e-8 avoids 0 div)
        clean = clean / (clean.std(dim=1, keepdim=True) + 1e-8)
        noisy = noisy / (noisy.std(dim=1, keepdim=True) + 1e-8)
        return {'noisy': noisy, 'clean': clean}


def main():
    
    set_seed(COMMON_CONFIG.get("SEED", 42))
    # Directory of this script: default location for pretraining logs and weights.
    # Caveat: the OUTPUT_DIR in config.PRETRAIN_CONFIG["PRETRAIN_SAVE_PATH"] differs from this;
    # the pretrain_stage1.pth written here is authoritative, train loads it via ckpt_path.
    project_dir = os.path.dirname(os.path.abspath(__file__))

    log_path = os.path.join(project_dir, "pretrain_stage1.log")              # training log (overwritten each run)
    ckpt_path = os.path.join(project_dir, "pretrain_stage1.pth")            # best weights (model_state_dict only)
    resume_path = os.path.join(project_dir, "pretrain_stage1_resume.pth")   # resume state (optimizer/scheduler/epoch)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"RSSM Stage 1 | Device: {device}")

    seq_len = COMMON_CONFIG["SEQ_LEN"]
    d_model = COMMON_CONFIG["D_MODEL"]
    n_ssm_blocks = COMMON_CONFIG.get("N_SSM_BLOCKS", 2)
    fs = COMMON_CONFIG["FS"]
    # Pretrain epoch count (currently the same 100 as config.PRETRAIN_CONFIG["EPOCHS"];
    # hardcoded in this script, update both when changing the config)
    n_epochs = 100
    batch_size = TRAIN_CONFIG["BATCH_SIZE"]

    dataset_root = TRAIN_CONFIG["DATASET_ROOT"]
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset not found: {dataset_root}")

    # Pretraining uses all 49 UBFC subjects (no cross-subject split, since this learns
    # identity-agnostic waveform denoising); step=TRAIN_STEP sets the window stride and data size
    # All 49 subjects for pretraining
    ds = TitanrPPGDataset(root_dir=dataset_root, seq_len=seq_len,
                          step=TRAIN_CONFIG["TRAIN_STEP"],
                          subject_ids=list(range(1, 50)), split_name="pretrain")
    logging.info(f"BVP samples: {len(ds)}")

    # Noise simulator: adds motion/illumination/sensor/compression/EMI/frame-drop degradation
    # by probability, so the model sees inputs close to real rPPG capture conditions
    # (probabilities match PRETRAIN_CONFIG)
    sim = PhysioNoiseSimulator(fs=fs, noise_probs={
        'motion': 0.9, 'illumination': 0.8, 'sensor': 1.0,
        'compression': 0.6, 'emi': 0.5, 'dropout': 0.4,
    })
    # DenoisingCollator synthesizes pairs online; pin_memory speeds up H2D copies,
    # drop_last drops the partial batch so a tiny tail does not destabilize stats/gradients
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        num_workers=get_num_workers(TRAIN_CONFIG.get("NUM_WORKERS", 2)),
                        pin_memory=True, drop_last=True, collate_fn=DenoisingCollator(sim))

    logging.info(f"Batches/epoch: {len(loader)} | Noise: motion+illum+sensor+comp+emi+dropout")

    # Build RSSM: use_fdf=True enables the frequency feedforward so the backbone can enhance the HR band
    model = RSSM(d_model=d_model, seq_len=seq_len, n_ssm_blocks=n_ssm_blocks,
                      roi_size=TRAIN_CONFIG.get("FACE_ROI_SIZE", 32),
                      dropout=TRAIN_CONFIG.get("DROPOUT", 0.15), fs=fs,
                      use_fdf=True).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logging.info(f"Params: {n_params:.2f}M | Arch: complex SSM + COB init")

    # Optimizer: AdamW + cosine annealing (lr decays smoothly to eta_min=1e-6 for late fine-tuning).
    # Caveat: lr=1e-3 here is hardcoded and differs from PRETRAIN_CONFIG["LEARNING_RATE"]=2e-4,
    # code is authoritative; check both places when tuning lr
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    # AMP only when the config enables it and we are on CUDA, forced off on CPU;
    # scaler handles gradient scaling, ctx is the autocast context (no-op when off)
    amp = bool(TRAIN_CONFIG.get("AMP", True) and device.type == "cuda")
    scaler = create_grad_scaler(amp)
    ctx = get_autocast_context(device, amp)

    # Resume
    # If a resume file exists, restore model/optimizer/scheduler and continue from the next epoch; best_loss too
    start_epoch, best_loss = 0, float("inf")
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", float("inf"))
        logging.info(f"Resumed at epoch {start_epoch}")

    # Three reconstruction loss weights: L1 per-point reconstruction dominates, negPearson
    # constrains waveform shape, in-band spectral L1 constrains peak position/magnitude;
    # nan_streak counts consecutive bad batches
    w_wave, w_pearson, w_freq = 1.0, 0.5, 0.3
    nan_streak = 0

    # Main training loop
    for epoch in range(start_epoch, n_epochs):
        model.train()
        losses = []
        for b, batch in enumerate(loader):
            # noisy/clean are both (B,L), already unit-variance normalized in the collator
            noisy, clean = batch['noisy'].to(device), batch['clean'].to(device)
            # Zero grads per batch (no gradient accumulation in this script)
            optimizer.zero_grad()
            with ctx:
                # denoise mode: takes noisy waveforms, returns (B,L) denoised waveforms (residual refinement)
                pred = model(noisy_bvp=noisy, mode='denoise')
                # Weighted sum of three losses: L1 for reconstruction, Pearson for shape, Freq for spectral peaks
                loss = (w_wave * F.l1_loss(pred, clean) +
                        w_pearson * pearson_loss(pred, clean) +
                        w_freq * cardiac_freq_loss(pred, clean, fs))

            # NaN guard: detect and skip bad batches
            if torch.isnan(loss) or torch.isinf(loss):
                nan_streak += 1
                logging.warning(f"Epoch {epoch+1} B {b}: NaN loss, skipping batch (streak={nan_streak})")
                if nan_streak > 50:
                    logging.error(f"Epoch {epoch+1}: NaN persisted for {nan_streak}+ batches! Loading best checkpoint and stopping.")
                    if os.path.exists(ckpt_path):
                        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
                    torch.save({"model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scheduler_state_dict": scheduler.state_dict(),
                                "epoch": epoch, "best_loss": best_loss}, resume_path)
                    return
                continue

            # NaN/Inf grad check
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            has_nan_grad = False
            for name, p in model.named_parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    has_nan_grad = True
                    break
            if has_nan_grad:
                nan_streak += 1
                logging.warning(f"Epoch {epoch+1} B {b}: NaN gradient, skipping batch (streak={nan_streak})")
                if nan_streak > 50:
                    logging.error(f"Epoch {epoch+1}: NaN grad persisted for {nan_streak}+ batches! Stopping.")
                    return
                scaler.update()
                continue

            nan_streak = 0
            nn = torch.nn.utils
            nn.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            if b % 50 == 0:
                logging.info(f"Epoch {epoch+1}/{n_epochs} | B {b}/{len(loader)} | Loss {loss.item():.6f}")

        # Update lr once per epoch (cosine annealing)
        scheduler.step()
        # Mean loss of this epoch (pretraining only reconstructs, no separate val set, use train mean for model selection)
        avg = np.mean(losses)
        logging.info(f"Epoch {epoch+1}/{n_epochs} | Avg Loss: {avg:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")
        # Overwrite the best weights only when the mean loss beats the best so far (loaded by Stage 2)
        if avg < best_loss:
            best_loss = avg
            torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
            logging.info(f"   Best (loss={best_loss:.6f})")
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch, "best_loss": best_loss}, resume_path)

    logging.info(f"Stage 1 done. Best loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
