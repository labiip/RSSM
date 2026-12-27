# RSSM
Code for "Camera-based heart-rate measurement using oscillatory state-space
modeling with cardiac-band initialization".

The model estimates a BVP waveform from facial video. Its state-space transition matrix
is initialised as a bank of damped oscillators covering 0.7-3.0 Hz instead of being
learned from scratch, and training is driven by a signal-domain objective (waveform
correlation, cardiac-band spectral L1, out-of-band energy) rather than a scalar HR
target. The network has 0.52 M parameters.

## Files
All modules live in the repository root because they import each other directly.
| File | What it does |
| --- | --- |
| `config.py` | Hyper-parameters: sampling rate, window length, loss weights, subject splits, filter thresholds |
| `rssm.py` | Model: face stem, temporal stem, complex SSM blocks, frequency readout |
| `frame_stem.py`, `temporal_stem.py` | Spatial and temporal stems |
| `parallel_scan.py` | Parallel scan for the complex state recurrence, pure PyTorch |
| `data_loader.py` | Sliding windows, CHROM/POS input, HR labels from reference BVP, caching |
| `utils.py` | Frequency-domain HR extraction, checkpoint helpers |
| `face_tracker.py` | Haar cascade face detection with smoothing |
| `noise_simulator.py` | Noise models used for pretraining |
| `pretrain.py` | Stage 1 denoising pretraining |
| `train.py` | Stage 2 fine-tuning |
| `evaluate.py` | Window-level MAE / RMSE / Pearson / Acc |
| `evaluate_frame_level.py` | Frame-level evaluation |
| `preprocess_mmpd.py`, `preprocess_pure.py` | Dataset preprocessing |
| `baseline_signal.py` | CHROM / POS / GREEN baselines |
| `physnet_model.py`, `physmamba_model.py`, `rhythmmamba_model.py` | Baseline models |
| `run_*.py` | Training and ablation runners |
| `results/` | Five-seed sweep results |

## Requirements
| Item | Value |
| --- | --- |
| Python | 3.9 or newer |
| PyTorch | 2.x (rFFT and complex tensors are used) |
| CUDA | any version supported by your PyTorch build; CPU works but is slow |
| GPU memory | about 4 GB with batch size 16 |
| Other packages | see `requirements.txt` |

```
pip install -r requirements.txt
```

`mamba_ssm` is only needed for the Mamba baselines. RSSM uses the pure-PyTorch
scan in `parallel_scan.py` and does not require a compiled CUDA extension.

Reference setting used for the reported numbers: PyTorch 2.x, one 12 GB GPU.
Fine-tuning UBFC-RPPG + PURE for 40 epochs takes roughly 7 hours on that setup.
MMPD is larger (660 video segments) and takes longer.

## Data
The code uses UBFC-RPPG, PURE and MMPD. Download them from their official pages and
follow the respective licences.

All three provide 30 fps video, so the waveform rate is 30 Hz and a 300-sample window
is 10 s. MMPD was recorded with a 200 Hz contact PPG, but the released `GT_ppg` array is
already aligned to the video frames; `preprocess_mmpd.py` uses it at 30 Hz and does not
resample it again. Predicted and reference waveforms are cropped with the same sample
indices and read out with the same 1024-point zero-padded FFT on a 30 Hz axis.

After preprocessing each video segment is one folder:

```
<DATASET_ROOT>/
  subject51_a0/
    auto_face_roi_32x32.npy     uint8   (N, 32, 32, 3)
    auto_bgr_feat_5roi.npy      float32 (N, 3)
    ground_truth.txt            BVP, HR, timestamp at 30 Hz
```

Point `TRAIN_CONFIG["DATASET_ROOT"]` in `config.py` at this directory, or set
`RPPG_DATA_ROOT`. Results are written under `outputs/` unless `RPPG_OUTPUT_DIR` is set.

Subject splits are defined at the top of each runner script. For the main experiment:

| Dataset | Train | Val | Test |
| --- | --- | --- | --- |
| UBFC-RPPG | 1-34 | 35-39 | 40-49 |
| PURE | 101-106 | 107-108 | 109-110 |

The PURE ids are offset by 100 to keep them in a separate namespace from UBFC and
MMPD. MMPD subjects occupy 51-83 and are split in `run_mmpd_dual_pt.py`.

## Preprocessing
```
python preprocess_mmpd.py 0 8     # worker id, number of workers
python preprocess_pure.py 0 8
```
Edit `SRC` and `DST` at the top of both scripts. `ROI_SIZE` must match
`config.TRAIN_CONFIG["FACE_ROI_SIZE"]` (32 in all experiments reported in the paper).

UBFC-RPPG is read from its video and `ground_truth.txt` directly; features are
extracted and cached on the first run. The first run of any dataset also builds the
window cache under `cache/`, which takes a few minutes and is reused afterwards.

## Training
Stage 1, optional but used in the paper:

```
python pretrain.py
```

Stage 2, main experiments:

```
CUDA_VISIBLE_DEVICES=0 python run_ubfc_pure.py
CUDA_VISIBLE_DEVICES=0 python run_mmpd_dual_pt.py
```

Both runners call `train_model()` and then `evaluate()`, and write checkpoints to
`outputs/<experiment>/`.

Ablations:

```
PRETRAIN_FULL=<ckpt> RANDOM_A=1 python run_mmpd_dual_pt.py   # remove the oscillator bank
python run_mmpd_dual_nores_pt.py                             # no residual
python run_mmpd_dual_real_pt.py                              # no POS branch
python run_mmpd_faceonly.py                                  # appearance only
```

`PRETRAIN_FULL` loads the Stage 1 checkpoint; without it the model is trained from
random initialisation, which is what the paper reports.

## Hyper-parameters
Defaults in `config.py` are the values used in the paper.

| Item | Value |
| --- | --- |
| Sampling rate | 30 Hz |
| Window length | 300 samples (10 s) |
| SSM hidden size | 256 |
| SSM blocks | 2 |
| Face ROI | 32 x 32 |
| Batch size | 16 |
| Optimizer | AdamW, lr 1e-4, weight decay 5e-3 |
| Epochs | 40, 5 warmup epochs |
| Dropout | 0.4 |
| Training window step | 10 frames |
| Validation step during training | 300 (non-overlapping, for checkpoint selection) |
| Validation step for reported metrics | 30 |
| Loss weights | waveform 2.0, spectral L1 3.0, out-of-band 0.3, scalar HR 0 |
| Quality filter | cardiac-band energy ratio 0.20, peak ratio 0.12, valid-HR ratio 0.60, RGB std 0.30 |
| Seeds | 42-46 for the five-seed results |
| Parameters | 0.515 M |

The validation step changes between training and testing for a reason: a 300-frame
step keeps checkpoint selection fast, while a 30-frame step gives the denser window
sampling used for the reported numbers.

## Evaluation
```
python evaluate.py <ckpt>
python evaluate.py outputs/ubfc_pure/rssm_ubfc_pure_best.pth
python evaluate_frame_level.py <ckpt> 30
```

Pass a checkpoint explicitly; the default in `config.INFER_CONFIG["MODEL_PATH"]` points
to a file that this repository does not ship.

`MAE` and `RMSE` are in BPM over all valid windows. `Pearson` is computed between
predicted and reference HR across windows, pooled over the test set, so part of it
reflects differences between subjects rather than tracking within a subject.


## Notes
Training checkpoints are not included in the repository. Reproducing the numbers
requires running the preprocessing and training steps above.

The RK3588 NPU deployment used for the latency numbers in the paper is a separate
wrapper around `rssm.py` and is not included here.


