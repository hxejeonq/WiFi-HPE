# WiFi-HPE

Code for the CVPR 2027 submission **"Is WiFi Pose Estimation Just Retrieval?
A Simple-Baseline Diagnosis and a Generalization-Aware Protocol"**.

This anonymous repository lets reviewers reproduce the MM-Fi (P1–P3 × S1–S3) and
Person-in-WiFi 3D results: the training-free kNN baseline (Sec. 4), the proposed
evaluation protocol (Sec. 5), and the codebook model with uncertainty (Sec. 6).

The paper and the supplementary material are in [`paper/`](paper/): [`main.pdf`](paper/main.pdf), [`supp.pdf`](paper/supp.pdf).

> Source comments and some `--help` texts are in Korean. Identifiers, CLI option names and this README are in English.

## Repository structure

```
WiFi-HPE-CVPR2027/
├── wifihpe/                 library code (imported, not run directly)
│   ├── config.py            paths and shared settings, overridable by env vars
│   ├── data/                MM-Fi and Person-in-WiFi 3D loaders
│   ├── model/               TCN encoder, codebook head + residual head, codebook construction
│   ├── metrics.py           MPJPE / PA-MPJPE
│   ├── protocol.py          proposed 1:1 protocol (calibrated threshold + Hungarian matching)
│   └── evaluate.py          checkpoint evaluation
├── scripts/                 entry points (python -m scripts.<name>)
├── baselines/dtpose/        configs, patch and scripts for our DT-Pose reproduction
├── paper/                   paper and supplementary material
└── tests/                   unit tests that run without the datasets
```

## Requirements

Python 3.11, PyTorch ≥ 2.1 with CUDA.

```bash
pip install -r requirements.txt
```

All commands are run from the repository root.

## Data preparation

### MM-Fi
Request the dataset at https://github.com/ybhbingo/MMFi_dataset.
Put the `E0x.zip` files in `data/MM-Fi/_download/`, then extract only the WiFi CSI and the 3D ground truth:

```bash
python -m scripts.prepare_mmfi                 # unzip wifi-csi/ and ground_truth.npy only
python -m wifihpe.data.mmfi --build-cache      # pre-processed CSI cache (~4.4 GB)
```

```
data/MM-Fi/
├── E01/ … E04/
│   └── S01/ … S40/
│       └── A01/ … A27/
│           ├── ground_truth.npy
│           └── wifi-csi/frame001.mat …
└── _cache/
```

### Person-in-WiFi 3D
Request the dataset at https://aiotgroup.github.io/Person-in-WiFi-3D/ and unzip it to `data/Person-in-WiFi-3D/wifi_dataset/`:

```bash
python -m scripts.prepare_piw3d                # CSI cache
```

```
data/Person-in-WiFi-3D/
├── wifi_dataset/
│   ├── train_data/  {train_data_list.txt, csi/, keypoint/}
│   └── test_data/   {test_data_list.txt,  csi/, keypoint/}
└── _cache/
```

Other locations can be set with `MMFI_ROOT`, `PIW3D_ROOT` and `RUNS_ROOT` (outputs, default `runs/`).

## Reproducing the tables

Two scripts run every experiment behind our tables with the exact settings, run names and
evaluation names that `scripts/make_tables.py` reads, and then print the tables:

```bash
bash scripts/reproduce_mmfi.sh     # MM-Fi P1-P3 x S1-S3, seeds 0-2
bash scripts/reproduce_piw3d.sh    # Person-in-WiFi 3D
DRY=1 bash scripts/reproduce_mmfi.sh   # print the commands without running them
SEEDS="0" bash scripts/reproduce_piw3d.sh   # a single seed
```

The DT-Pose rows are read from `runs/dtpose_export/`, the last-epoch predictions of our re-run of the
official DT-Pose code; `baselines/dtpose/` explains how to produce them.

## Running single steps

All results in the paper use `POSE_TOPK=5` (five pose hypotheses per person).
`POSE_RUN_TAG` names a run; training and evaluation must use the same value. Use a new tag for every
seed or setting: training resumes from `last.ckpt` when the run directory already exists.

**Training-free kNN baseline (Sec. 4)**
```bash
python -m scripts.knn_baseline mmfi P1         # also P2, P3
python -m scripts.knn_baseline piw3d official  # also xenv1, xenv2, xenv5
```

**Codebook model on MM-Fi (Sec. 6).** The encoder is first pre-trained without labels on the
training CSI. For S1 the test (subject, action) pairs of the protocol are left out.
```bash
python -m scripts.pretrain_ssl mmfi --split S1 --protocol P1 \
    --epochs 30 --mask-ratio 0.8 --contrast 1.0 --seed 0 --out runs/ssl/mmfi_S1_P1_s0.pt
export POSE_TOPK=5 POSE_RUN_TAG=sslhardcalx_s0
python -m scripts.train mmfi --protocol P1 --split S1 \
    --epochs 100 --label-smoothing 0.1 --calib-frac 0.1 --val-on-calib \
    --seed 0 --init-encoder runs/ssl/mmfi_S1_P1_s0.pt
python -m scripts.evaluate --public mmfi --protocol P1 --split-mmfi S1 --name test
```

**Codebook model on Person-in-WiFi 3D.** Single person, 9 consecutive frames, 600 epochs.
Pre-training did not help on the calibration split, so it is not used here.
```bash
export POSE_TOPK=5 POSE_RUN_TAG=e600cal_s0
python -m scripts.train piw3d --split official --persons 1 --frames 9 --epochs 600 --seed 0 \
    --label-smoothing 0.1 --calib-frac 0.1 --val-on-calib
python -m scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --name test
```

For the direct-regression baseline, use `POSE_TOPK=1` and add `--num-candidates 1` to both commands.
The checkpoint is selected (by the MPJPE of the full expectation), and the temperature and threshold
are calibrated, on a calibration split held out from train (`--calib-frac 0.1 --val-on-calib`). Reported numbers are the
mean ± std over seeds 0, 1, 2.

**Proposed protocol (Sec. 5) and uncertainty**
```bash
python -m scripts.evaluate ... --save-pred runs/pred      # writes pred_val.npz and pred_calib.npz
python -m scripts.evaluate_protocol --pred runs/pred/pred_val.npz --calib runs/pred/pred_calib.npz
python -m scripts.uncertainty mmfi --split S1 --tags sslhardcalx_s0 sslhardcalx_s1 sslhardcalx_s2
```

**Tables**
```bash
python -m scripts.make_tables
```

## How the reported numbers are computed

These details are not all stated in the paper; the code follows them so that it reproduces the paper.

- **± in the tables** is the population standard deviation (`np.std`, ddof = 0) over the three seeds.
- **kNN and mean pose on MM-Fi**: PA-MPJPE is computed on every third test frame; MPJPE and the other errors use all frames.
  Our model uses all frames for every error.
- **Multi-person kNN "single prediction per person"** (supplementary, Person-in-WiFi 3D 1–2 and 1–3 persons):
  the prediction is the people of the nearest training frame, paired with the ground truth in slot order
  (sorted by pelvis x). Frames where the nearest frame has fewer people are skipped (0.5% / 1.5% of frames),
  and the error is averaged per frame. The proposed one-to-one protocol (`wifihpe/protocol.py`) is used for our models.
- **Mean pose and Random-100 on Person-in-WiFi 3D** are computed by `scripts.knn_baseline`
  (`const`, `random100_official`). `scripts/make_tables.py` prints the values from our run.
- **Calibration split**: on MM-Fi it is 10% of the training subjects of each action, held out as whole (subject, action) sequences, so in S2 and S3
  it comes from training subjects and environments. On Person-in-WiFi 3D it is a time block (provided split)
  or whole sequences (cross-environment splits).

## Tests
```bash
python -m tests.test_metrics      # likewise test_protocol, test_mmfi3d, test_piw3d, test_topk, ...
```

## Acknowledgements

MM-Fi data loading and protocol/split definitions follow the official
[MM-Fi toolbox](https://github.com/ybhbingo/MMFi_dataset). The Person-in-WiFi 3D
official metric follows the [Person-in-WiFi 3D](https://aiotgroup.github.io/Person-in-WiFi-3D/) release.
We thank the authors for making their data and code available.

## Citation

Withheld for anonymous review.
