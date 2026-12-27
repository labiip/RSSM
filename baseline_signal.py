import os
import numpy as np
from config import TRAIN_CONFIG, COMMON_CONFIG, PHYSIO_CONFIG

fs = COMMON_CONFIG["FS"]              # sampling rate (30 fps for UBFC)
root = TRAIN_CONFIG["DATASET_ROOT"]   # dataset root (one sub-folder per subject)
subjects = set(TRAIN_CONFIG["TEST_SUBJECTS"])
seq_len = COMMON_CONFIG["SEQ_LEN"]    # evaluation window length, 300 frames = 10 s @30fps
step = 30          # same convention as per-frame evaluation: sliding step fixed at 30 frames (1 s), so every method uses exactly the same windows
lo, hi = PHYSIO_CONFIG["HR_BAND"]     # HR search band (Hz), usually 0.7~3.0 Hz ~ 42~180 BPM


def fft_hr(sig):
    
    sig = np.asarray(sig, np.float32)
    if len(sig) < 16:
        return np.nan
    sig = sig - sig.mean()
    s = sig / (sig.std() + 1e-8)
    sw = s * np.hanning(len(sig))
    nfft = max(1024, 1 << int(np.ceil(np.log2(len(sig)))))
    spec = np.abs(np.fft.rfft(sw, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    m = (freqs >= lo) & (freqs <= hi)
    return freqs[m][np.argmax(spec[m])] * 60.0


def channels(bgr):
   
    return bgr[:, 2].astype(np.float32), bgr[:, 1].astype(np.float32), bgr[:, 0].astype(np.float32)


def chrom_signal(bgr):
    
    R, G, B = channels(bgr)
    X = R - G
    Y = 0.5 * R + 0.5 * G - B
    X = X - X.mean()
    Y = Y - Y.mean()
    a = X.std() / (Y.std() + 1e-8)
    return X - a * Y


def pos_signal(bgr):
    
    C = bgr.astype(np.float32) - bgr.astype(np.float32).mean(axis=0)
    P = np.array([[0, 1, -1], [-2, 1, 1]], np.float32)
    S = C @ P.T
    a = S[:, 0].std() / (S[:, 1].std() + 1e-8)
    return S[:, 0] + a * S[:, 1]


def load_subject(folder):
    
    feat = np.load(os.path.join(root, folder, "auto_bgr_feat_5roi.npy"), allow_pickle=False)
    gt = np.loadtxt(os.path.join(root, folder, "ground_truth.txt"))
    if gt.shape[0] == 3:
        bvp = gt[0].astype(np.float32)
    elif gt.shape[1] == 3:
        bvp = gt[:, 0].astype(np.float32)
    else:
        bvp = None
    return feat, bvp


def main():
    
    folders = [f for f in os.listdir(root)
               if os.path.isdir(os.path.join(root, f)) and not f.startswith("offline_cache_dir")]
    rows = {"g": [], "chrom": [], "pos": [], "gt": []}
    n_win = 0
    for folder in sorted(folders):
        sid = None
        try:
            sid = int(folder.replace("subject", ""))
        except ValueError:
            continue
        if sid not in subjects:
            continue
        try:
            feat, bvp = load_subject(folder)
        except Exception as e:
            print(f"  skip {folder}: {e}")
            continue
        if bvp is None or len(feat) < seq_len or len(bvp) < seq_len:
            continue
        # The BGR features and the BVP may differ by a few frames (dropped frames / marker offset);
        # truncate to the common length so both signals are time aligned inside a window.
        n = min(len(feat), len(bvp))
        feat, bvp = feat[:n], bvp[:n]
        for s in range(0, n - seq_len + 1, step):
            e = s + seq_len
            # four methods on the same window: GREEN uses the G channel only, CHROM/POS use all
            # three channels, GT uses the reference BVP.
            rows["g"].append(fft_hr(channels(feat[s:e])[1]))
            rows["chrom"].append(fft_hr(chrom_signal(feat[s:e])))
            rows["pos"].append(fft_hr(pos_signal(feat[s:e])))
            rows["gt"].append(fft_hr(bvp[s:e]))
            n_win += 1

    print(f"test windows: {n_win}\n")
    print("=" * 66)
    print(f"{'method':12s} {'mean':>7s} {'std':>6s} {'MAE':>7s} {'r(gt)':>7s}")
    print("=" * 66)
    gt = np.array(rows["gt"], np.float32)
    for name, key in [("G-chan", "g"), ("CHROM", "chrom"), ("POS", "pos"), ("GT-BVP(label)", "gt")]:
        v = np.array(rows[key], np.float32)
        # Keep finite values only (windows that returned nan are dropped) and stay aligned with gt per window.
        m = np.isfinite(v) & np.isfinite(gt)
        vv, gg = v[m], gt[m]
        mae = np.mean(np.abs(vv - gg))
        r = np.corrcoef(vv, gg)[0, 1]
        print(f"{name:12s} {vv.mean():7.2f} {vv.std():6.2f} {mae:7.2f} {r:+7.3f}")


if __name__ == "__main__":
    main()
