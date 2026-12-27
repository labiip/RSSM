import os
import sys
import re
import json
import argparse

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--smoke", action="store_true",
                help="run 1 epoch + one eval only, to confirm the pipeline and config before "
                     "the real run; results stay out of the formal stats")
a = ap.parse_args()

# Clear every switch that can change model structure, init or training behavior first.
# rssm.py / train.py read os.environ directly at import or in forward, so a single
# leftover in the server shell means the run is not the paper's main-experiment model.
# This has to happen before importing config / rssm.
_STRUCTURAL_SWITCHES = [
    "PRETRAIN_FULL",  # transfer-learning init (the main experiment uses random init)
    "FACE_ONLY",      # zero the CHROM/POS branches during training
    "REAL_ONLY",      # real-valued SSM (complex -> real)
    "NO_RESIDUAL",    # drop the output residual
    "RANDOM_A",       # drop the COB heart-band frequency prior
    "BPM_TEMP",       # BPM supervision temperature (main experiment keeps the 0.05 default)
    "NO_FDF",         # replace the frequency-domain FFN with LayerNorm (server-side ablation)
]
for _k in _STRUCTURAL_SWITCHES:
    if _k in os.environ:
        print(f"[PREFLIGHT] clearing leftover env var {_k}={os.environ[_k]}", flush=True)
        os.environ.pop(_k, None)

import config

# Training config: matches run_ubfc_pure.py (the main experiment) item by item, do not change
# run_ubfc_pure.py overrides only the three settings below, the rest (ROI 32 / batch 16 /
# lr 1e-4 / TRAIN_STEP 10 / VAL_STEP 300 / cardio_v5_bvphr / random init) stay at config defaults.
EPOCHS = 1 if a.smoke else 40
config.TRAIN_CONFIG["EPOCHS"] = EPOCHS
config.TRAIN_CONFIG["CURRICULUM_SEQ_LENS"] = [300]
config.TRAIN_CONFIG["CURRICULUM_EPOCHS"] = [EPOCHS]
config.COMMON_CONFIG["SEED"] = a.seed

from train import train_model
from evaluate import evaluate

TRAIN = list(range(1, 35)) + list(range(101, 107))   # UBFC 1-34 + PURE 101-106
VAL = list(range(35, 40)) + list(range(107, 109))    # UBFC 35-39 + PURE 107-108
TEST_UBFC = list(range(40, 50))                      # UBFC 40-49
TEST_PURE = list(range(109, 111))                    # PURE 109-110

SUFFIX = "_smoke" if a.smoke else ""
tag = f"ubfc_pure_s{a.seed}{SUFFIX}"
out_dir = os.path.join(PROJ, "outputs", "sweep_ubfc_pure",
                       f"seed{a.seed}{SUFFIX}")
results_path = os.path.join(out_dir, "results.json")


def preflight_checks():
    
    s_tr, s_va, s_te = set(TRAIN), set(VAL), set(TEST_UBFC) | set(TEST_PURE)
    assert not (s_tr & s_va), f"train/val overlap: {sorted(s_tr & s_va)}"
    assert not (s_tr & s_te), f"train/test overlap: {sorted(s_tr & s_te)}"
    assert not (s_va & s_te), f"val/test overlap: {sorted(s_va & s_te)}"
    assert config.TRAIN_CONFIG["FACE_ROI_SIZE"] == 32, "main experiment uses a 32x32 ROI"
    assert config.TRAIN_CONFIG["CACHE_VERSION"] == "cardio_v5_bvphr", "cache version must match the main experiment"
    assert config.TRAIN_CONFIG["ENABLE_TIME_ALIGNMENT"] is False, "main experiment disables time-axis resampling"
    assert config.TRAIN_CONFIG["AMP"] is False, "complex SSM runs with AMP off"
    assert config.TRAIN_CONFIG.get("ADV_LOSS_W", 0.0) == 0.0, "GRL is disabled"
    assert not os.environ.get("PRETRAIN_FULL"), "main experiment uses random init, pretrained weights must not load"

    if os.path.exists(results_path):
        print(f"[PREFLIGHT] result already present {results_path}, seed counted as done, skipping.", flush=True)
        return False

    stale = [f for f in os.listdir(out_dir) if f.endswith("_resume.pth")] \
        if os.path.isdir(out_dir) else []
    if stale:
        raise RuntimeError(
            f"stale checkpoint {stale} with no results.json: the previous run was interrupted. "
            f"resume does not restore RNG state, so continuing is not equivalent to one clean run, "
            f"delete the dir and rerun: {out_dir}")
    return True


def config_snapshot():
    """Record every key variable actually in effect for this run, dumped for later checking. """
    import torch
    snap = {
        "seed": config.COMMON_CONFIG["SEED"],
        "smoke": a.smoke,
        "common": {k: config.COMMON_CONFIG[k]
                   for k in ("FS", "SEQ_LEN", "D_MODEL", "N_SSM_BLOCKS", "SEED")},
        "train": {k: config.TRAIN_CONFIG[k] for k in (
            "BATCH_SIZE", "LEARNING_RATE", "WEIGHT_DECAY", "EPOCHS",
            "TRAIN_STEP", "VAL_STEP", "NUM_WORKERS", "AMP", "GRAD_CLIP",
            "DROPOUT", "WAVE_LOSS_W", "BPM_LOSS_W", "FREQ_LOSS_W",
            "HR_HEAD_LOSS_W", "OUTBAND_LOSS_W", "ADV_LOSS_W",
            "GRL_WARMUP_EPOCHS", "GRL_ALPHA_MAX",
            "CURRICULUM_SEQ_LENS", "CURRICULUM_EPOCHS", "LR_WARMUP_EPOCHS",
            "USE_BVP_DERIVED_HR_LABEL", "ENABLE_QUALITY_FILTER",
            "ENABLE_TIME_ALIGNMENT", "FACE_ROI_SIZE", "CACHE_VERSION",
            "INPUT_AUG_SCALE", "INPUT_AUG_NOISE",
            "FACE_AUG_BRIGHTNESS", "FACE_AUG_CONTRAST",
            "BVP_SPECTRAL_AUG", "BVP_SPECTRAL_NOISE")},
        "grad_accum": int(config.TRAIN_CONFIG.get("GRAD_ACCUM", 1)),
        "dataset_root": config.TRAIN_CONFIG["DATASET_ROOT"],
        "dataset_root_exists": os.path.isdir(config.TRAIN_CONFIG["DATASET_ROOT"]),
        "splits": {"train": TRAIN, "val": VAL,
                   "test_ubfc": TEST_UBFC, "test_pure": TEST_PURE},
        "env_switches": {k: os.environ.get(k, None) for k in _STRUCTURAL_SWITCHES},
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "device_count": torch.cuda.device_count(),
    }
    with open(os.path.join(out_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2, ensure_ascii=False)
    print("[PREFLIGHT] effective config:", flush=True)
    for k, v in snap["train"].items():
        print(f"    {k} = {v}", flush=True)
    print(f"    grad_accum = {snap['grad_accum']} | cudnn_enabled = {snap['cudnn_enabled']} "
          f"| gpu = {snap['gpu']} | cuda = {snap['cuda']} | torch = {snap['torch']}", flush=True)
    print(f"    splits: train={len(TRAIN)} val={len(VAL)} "
          f"test_ubfc={len(TEST_UBFC)} test_pure={len(TEST_PURE)}", flush=True)
    return snap


class _Tee:
    
    def __init__(self, *streams):
        self.streams = streams
        self.chunks = []

    def write(self, s):
        self.chunks.append(s)
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _parse_metrics(text):
    
    m = re.search(
        r"MAE:\s*([\d.]+)\s+RMSE:\s*([\d.]+)\s+StdErr:\s*([\d.]+)\s+Pearson:\s*(-?[\d.]+)",
        text)
    acc = re.search(r"Acc<3:\s*([\d.]+)%.*?Acc<5:\s*([\d.]+)%.*?Acc<8:\s*([\d.]+)%",
                    text, re.S)
    valid = re.search(r"Valid:\s*(\d+)/(\d+)", text)
    out = {"MAE": None, "RMSE": None, "StdErr": None, "Pearson": None,
           "Acc3": None, "Acc5": None, "Acc8": None,
           "valid": None, "total": None}
    if m:
        out["MAE"] = float(m.group(1))
        out["RMSE"] = float(m.group(2))
        out["StdErr"] = float(m.group(3))
        out["Pearson"] = float(m.group(4))
    if acc:
        out["Acc3"] = float(acc.group(1))
        out["Acc5"] = float(acc.group(2))
        out["Acc8"] = float(acc.group(3))
    if valid:
        out["valid"] = int(valid.group(1))
        out["total"] = int(valid.group(2))
    return out


def main():
    os.makedirs(out_dir, exist_ok=True)
    print(f"[SWEEP-UBFC-PURE] seed={a.seed} smoke={a.smoke} "
          f"train={len(TRAIN)} val={len(VAL)} out={out_dir}", flush=True)
    if not preflight_checks():
        return
    snap = config_snapshot()

    # 1) train: VAL_STEP is still the config default 300, same selection rule as the main experiment
    train_model(train_subjects=TRAIN, val_subjects=VAL, out_dir=out_dir, tag=tag)
    best_path = os.path.join(out_dir, f"rssm_{tag}_best.pth")

    # 2) eval: switch to step-30 overlapping windows, same protocol as the paper table and baselines
    config.TRAIN_CONFIG["VAL_STEP"] = 30

    eval_log = os.path.join(out_dir, "eval_stdout.log")
    buf = open(eval_log, "w", encoding="utf-8")
    old_stdout = sys.stdout
    tee = _Tee(old_stdout, buf)
    sys.stdout = tee
    sections = {}
    try:
        for name, subjects in [("UBFC", TEST_UBFC), ("PURE", TEST_PURE)]:
            print(f"\n\n##### EVAL {name} (step-30) #####", flush=True)
            start = len(tee.chunks)
            evaluate(model_path=best_path, test_subjects=subjects)
            sections[name] = _parse_metrics("".join(tee.chunks[start:]))
    finally:
        sys.stdout = old_stdout
        buf.close()

    results = {
        "experiment": "ubfc_pure",
        "seed": a.seed,
        "smoke": a.smoke,
        "train_subjects": TRAIN,
        "val_subjects": VAL,
        "test_ubfc": TEST_UBFC,
        "test_pure": TEST_PURE,
        "protocol": {"train_val_step": 300, "eval_val_step": 30,
                     "epochs": EPOCHS, "roi": 32,
                     "cache": "cardio_v5_bvphr", "pretrain_full": False},
        "metrics": sections,
        "config_snapshot": snap,
        "best_ckpt": best_path,
        "done": True,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    for name in ("UBFC", "PURE"):
        s = sections.get(name, {})
        print(f"[SWEEP-UBFC-PURE] seed={a.seed} {name}: MAE={s.get('MAE')} "
              f"RMSE={s.get('RMSE')} r={s.get('Pearson')}", flush=True)
    print(f"[SWEEP-UBFC-PURE] finished seed={a.seed}", flush=True)


if __name__ == "__main__":
    main()
