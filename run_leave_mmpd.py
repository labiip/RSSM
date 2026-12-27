import os, sys

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import config

# The UBFC+PURE model is 32x32, keep it consistent with training
config.TRAIN_CONFIG["FACE_ROI_SIZE"] = 32
config.TRAIN_CONFIG["CACHE_VERSION"] = "cardio_v5_bvphr"
config.TRAIN_CONFIG["VAL_STEP"] = 300

from evaluate import evaluate

MMPD_ALL = list(range(51, 84))   # whole-block holdout: all 33 MMPD subjects


def main():
    best_path = os.path.join(PROJ, "outputs", "ubfc_pure", "rssm_ubfc_pure_best.pth")
    print(f"[LODO-leave_mmpd] evaluating all {len(MMPD_ALL)} MMPD subjects with the UBFC+PURE model")
    evaluate(model_path=best_path, test_subjects=MMPD_ALL)


if __name__ == "__main__":
    main()
