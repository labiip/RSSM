import os, sys

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import config

# Quick check: step=30 (same as mmpd_own), 10 epochs
config.TRAIN_CONFIG["TRAIN_STEP"] = 30
config.TRAIN_CONFIG["EPOCHS"] = 10
config.TRAIN_CONFIG["CURRICULUM_SEQ_LENS"] = [300]
config.TRAIN_CONFIG["CURRICULUM_EPOCHS"] = [10]

from train import train_model
from evaluate import evaluate

TRAIN = list(range(51, 73))
VAL = list(range(73, 78))
TEST = list(range(78, 84))


def main():
    os.environ["FACE_ONLY"] = "1"
    out_dir = os.path.join(PROJ, "outputs", "mmpd_faceonly")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[MMPD-FACEONLY] train={len(TRAIN)} val={len(VAL)} test={len(TEST)}")
    train_model(train_subjects=TRAIN, val_subjects=VAL, out_dir=out_dir, tag="mmpd_faceonly")
    best_path = os.path.join(out_dir, "rssm_mmpd_faceonly_best.pth")
    evaluate(model_path=best_path, test_subjects=TEST)


if __name__ == "__main__":
    main()
