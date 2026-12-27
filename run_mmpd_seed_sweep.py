import os
import sys
import argparse
import json

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True,
                choices=["dual", "nores", "real", "nocob", "facemain"])
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()

# variant -> env switch (maps one-to-one to the historical run scripts)
# These must be in os.environ before importing config: config reads the switches at
# import time to decide whether the net keeps the residual branch / only the real
# channel / random perturbation / face branch only. Late env changes have no effect.
VARIANTS = {
    "dual": {},                        # run_mmpd_facemain_pt_dual.py (main row, 13.55)
    "nores": {"NO_RESIDUAL": "1"},     # run_mmpd_dual_nores_pt.py   (13.31)
    "real": {"REAL_ONLY": "1"},        # run_mmpd_dual_real_pt.py    (13.74)
    "nocob": {"RANDOM_A": "1"},        # COB ablation                (17.60)
    "facemain": {"FACE_ONLY": "1"},    # run_mmpd_facemain_pt.py     (16.28)
}
for k, v in VARIANTS[a.variant].items():
    os.environ[k] = v

import config

# One shared training config for all 5 variants, only the env switches above differ, so each
# ablation changes exactly one factor.
# ROI 64: the UBFC+PURE pretrain ran at 64x64, matching that resolution is what lets the
# pretrained weights load directly.
config.TRAIN_CONFIG["FACE_ROI_SIZE"] = 64
config.TRAIN_CONFIG["CACHE_VERSION"] = "cardio_v6_roi64"   # cache is bound to roi64, a new resolution re-preprocesses
config.TRAIN_CONFIG["BATCH_SIZE"] = 4
config.TRAIN_CONFIG["GRAD_ACCUM"] = 4                     # 4x4 = effective batch 16, fits one GPU and keeps training stable
config.TRAIN_CONFIG["LEARNING_RATE"] = 5e-5
config.TRAIN_CONFIG["TRAIN_STEP"] = 30                    # train window step 30 frames (~1.2s), same as the other runs
config.TRAIN_CONFIG["EPOCHS"] = 40
config.TRAIN_CONFIG["CURRICULUM_SEQ_LENS"] = [300]        # curriculum: 300-frame sequences from epoch 0, no staged growth
config.TRAIN_CONFIG["CURRICULUM_EPOCHS"] = [40]
config.TRAIN_CONFIG["VAL_STEP"] = 30      # one step-30 val/eval protocol
config.TRAIN_CONFIG["NUM_WORKERS"] = 2    # lower memory/CPU contention with parallel runs (no effect on results)
config.COMMON_CONFIG["SEED"] = a.seed     # seed injection (read by set_seed inside train_model)

# TITAN Xp is Pascal (sm_61) and cuDNN 9.24 no longer ships conv engines for it,
# which throws "GET was unable to find an engine". Disable cuDNN and use the ATen path.
import torch
torch.backends.cudnn.enabled = False

from train import train_model
from evaluate import evaluate

# Subject split: MMPD provides 51-83, 33 people, split by person so nobody spans two sets
# train 51-72 (22) / val 73-77 (5, picks best.pth) / test 78-83 (6, eval only)
TRAIN = list(range(51, 73))
VAL = list(range(73, 78))
TEST = list(range(78, 84))

# Transfer-learning start point: the UBFC+PURE pretrained weights, shared by every variant so
# init differences cannot contaminate the ablation
PRETRAIN = os.path.join(PROJ, "outputs", "ubfc_pure", "rssm_ubfc_pure_best.pth")

# tag builds the weight/log filenames; out_dir splits by <variant>/<seed> so restarts and
# parallel GPUs never overwrite each other
tag = f"mmpd_{a.variant}_s{a.seed}"
out_dir = os.path.join(PROJ, "outputs", "sweep_mmpd", a.variant, f"seed{a.seed}")
os.makedirs(out_dir, exist_ok=True)   # exist_ok: a retry finds the dir already there

print(f"[SWEEP] variant={a.variant} seed={a.seed} env={VARIANTS[a.variant]} "
      f"val_step={config.TRAIN_CONFIG['VAL_STEP']} out={out_dir}", flush=True)

# Check the pretrain ckpt before training: fail right away instead of failing inside
# train_model ten minutes in
if not os.path.exists(PRETRAIN):
    raise FileNotFoundError(f"pretrain checkpoint missing: {PRETRAIN}")
os.environ["PRETRAIN_FULL"] = PRETRAIN   # hand over via env var, train_model decides how to load

# 1) train (writes resume.pth for restarts) -> 2) eval the best-on-val weights on test 78-83
train_model(train_subjects=TRAIN, val_subjects=VAL, out_dir=out_dir, tag=tag)
# ckpt naming matches train_model, build the path with the same rule
best_path = os.path.join(out_dir, f"rssm_{tag}_best.pth")
evaluate(model_path=best_path, test_subjects=TEST)

# sweep_meta.json is the only "this cell is finished" marker, so it is written after both
# train and eval end: a log file also has content when a run is killed or OOMs, which cannot
# separate done from half-done, so the queue skips finished cells by this file alone.
meta = {"variant": a.variant, "seed": a.seed, "env": VARIANTS[a.variant],
        "out_dir": out_dir, "best": best_path, "done": True}
with open(os.path.join(out_dir, "sweep_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"[SWEEP] finished variant={a.variant} seed={a.seed}", flush=True)
