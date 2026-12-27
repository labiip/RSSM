import os, sys
import torch
import numpy as np
from torch.utils.data import DataLoader

from config import COMMON_CONFIG, TRAIN_CONFIG, PHYSIO_CONFIG
from rssm import RSSM
from data_loader import TitanrPPGDataset
from utils import DifferentiablePhysioExtractor, safe_torch_load


def _valid_mask(gt, pred, hr_min=30.0, hr_max=200.0):
    
    gt, pred = np.asarray(gt, np.float32), np.asarray(pred, np.float32)
    return (np.isfinite(gt) & np.isfinite(pred)
            & (gt >= hr_min) & (gt <= hr_max)
            & (pred >= hr_min) & (pred <= hr_max))


def evaluate(model_path=None, test_subjects=None):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVAL] RSSM | Device: {device}")

    project_dir = os.path.dirname(os.path.abspath(__file__))

    if model_path is None:
        model_path = os.path.join(project_dir, "rssm_best.pth")
    if not os.path.exists(model_path):
        print(f"[ERROR] Checkpoint not found: {model_path}")
        return

    # Config
    seq_len = COMMON_CONFIG.get("SEQ_LEN", 300)
    d_model = COMMON_CONFIG.get("D_MODEL", 256)
    fs = COMMON_CONFIG.get("FS", 30.0)
    n_ssm_blocks = COMMON_CONFIG.get("N_SSM_BLOCKS", 2)
    roi_size = TRAIN_CONFIG.get("FACE_ROI_SIZE", 32)
    dropout = TRAIN_CONFIG.get("DROPOUT", 0.15)
    # VAL_STEP: sliding-window step (frames). Default 300 means non-overlapping windows,
    # but papers use 30 (1 s step) for more effective windows and lower estimate variance;
    # the eval_*_step30.py scripts hardcode it before import so all tables share one basis.
    val_step = TRAIN_CONFIG.get("VAL_STEP", 300)
    batch_size = TRAIN_CONFIG.get("BATCH_SIZE", 8)

    if test_subjects is None:
        test_subjects = TRAIN_CONFIG["TEST_SUBJECTS"]

    # Model
    # Architecture hyperparams must match training, otherwise load_state_dict mismatches heavily.
    # NO_FDF=1 is the ablation switch: replaces the frequency feedforward with LayerNorm, must match training.
    use_fdf = os.environ.get("NO_FDF", "0") != "1"
    model = RSSM(d_model=d_model, seq_len=seq_len, n_ssm_blocks=n_ssm_blocks,
                      roi_size=roi_size, dropout=dropout, fs=fs,
                      use_fdf=use_fdf).to(device)
    print(f"[INFO] use_fdf={use_fdf} (NO_FDF={os.environ.get('NO_FDF', '0')})")
    ckpt = safe_torch_load(model_path, map_location=device)
    # Accept both save formats: full training state dict, or a bare state_dict.
    sd = ckpt.get("model_state_dict", ckpt)
    m, u = model.load_state_dict(sd, strict=False)
    if m: print(f"[WARN] Missing {len(m)} keys")
    model.eval()

    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[INFO] Loaded: {os.path.basename(model_path)} | Params: {n_p:.2f}M")

    # Dataset
    # split_name="test": part of the cache dir name, so test cache never overwrites train/val;
    # step=val_step: same window granularity as training and validation, sample count stays reproducible.
    ds = TitanrPPGDataset(root_dir=TRAIN_CONFIG["DATASET_ROOT"],
                          seq_len=seq_len, step=val_step,
                          subject_ids=test_subjects, split_name="test")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)
    print(f"[INFO] Test: {len(ds)} samples | subjects {test_subjects}")

    # Differentiable FFT peak picker: same implementation as the training HR loss,
    # so the evaluation readout matches the training supervision and the basis cannot drift.
    extractor = DifferentiablePhysioExtractor(fs=fs).to(device)

    all_fft_p, all_fft_t = [], []
    all_head_p, all_head_t = [], []

    with torch.no_grad():
        for batch in loader:
            face = batch['face_roi'].to(device)
            xr = batch['input_real'].to(device)
            xi = batch['input_imag'].to(device)
            thr = batch['target_hr'].cpu().numpy()

            bvp_p, hr_p = model(face_roi=face, x_real=xr, x_imag=xi, mode='finetune')
            # clamp to ±3: only guards against extreme values (bad early weights) overflowing rfft,
            # normal outputs are untouched; temperature=0.05 makes soft-argmax nearly single-peak.
            fft_p = extractor(torch.clamp(bvp_p, -3.0, 3.0),
                              freq_range=PHYSIO_CONFIG["HR_BAND"],
                              temperature=0.05).cpu().numpy()
            head_p = hr_p.cpu().numpy()

            # Both readouts share the same gt batch, so waveform readout and regression head compare directly.
            all_fft_p.extend(fft_p.flatten().tolist())
            all_fft_t.extend(thr.flatten().tolist())
            all_head_p.extend(head_p.flatten().tolist())
            all_head_t.extend(thr.flatten().tolist())

    all_fft_p = np.array(all_fft_p, np.float32)
    all_fft_t = np.array(all_fft_t, np.float32)
    all_head_p = np.array(all_head_p, np.float32)
    all_head_t = np.array(all_head_t, np.float32)

    print("\n" + "=" * 56)
    print("  RSSM Test Report")
    print("=" * 56)

    for name, p, t in [("FFT(BVP) vs BVP-HR", all_fft_p, all_fft_t),
                        ("HR Head  vs BVP-HR", all_head_p, all_head_t)]:
        m = _valid_mask(t, p)
        pp, tt = p[m], t[m]
        if len(pp) < 2:
            print(f"\n  [{name}] Too few valid samples ({len(pp)})")
            continue

        # All four below are in BPM; Pearson is dimensionless.
        mae = np.mean(np.abs(pp - tt))                  # mean absolute error (BPM)
        rmse = np.sqrt(np.mean((pp - tt) ** 2))         # root mean squared error (BPM)
        std = np.std(np.abs(pp - tt))                   # std of the absolute error (BPM)
        pear = np.corrcoef(pp, tt)[0, 1] if len(pp) > 1 else 0   # correlation between predicted and true HR
        a3 = np.mean(np.abs(pp - tt) <= 3) * 100        # share of windows with error ≤3 BPM (%)
        a5 = np.mean(np.abs(pp - tt) <= 5) * 100        # share of windows with error ≤5 BPM (%)
        a8 = np.mean(np.abs(pp - tt) <= 8) * 100        # share of windows with error ≤8 BPM (%)

        print(f"\n  [{name}]")
        print(f"  MAE: {mae:.2f}  RMSE: {rmse:.2f}  StdErr: {std:.2f}  Pearson: {pear:.4f}")
        print(f"  Acc<3: {a3:.1f}%  Acc<5: {a5:.1f}%  Acc<8: {a8:.1f}%")
        print(f"  Valid: {len(pp)}/{len(p)}")

    print("\n" + "-" * 56)
    print(f"  Label: {'BVP-derived' if TRAIN_CONFIG.get('USE_BVP_DERIVED_HR_LABEL', True) else 'ECG gold'}")
    print("-" * 56)


if __name__ == "__main__":
    mp = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate(mp)
