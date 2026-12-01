# DT-Pose reproduction kit

The DT-Pose rows in our tables come from the official DT-Pose code
(https://github.com/cseeyangchen/DT-Pose, commit `2fbbef2`). The official repository has no
license file, so we do not redistribute its code. This folder holds everything else we used:
a patch, our configs (adapted from the official configs), a run script, and an export script.

## What the patch changes

`dtpose_compat.patch` only makes the code run. It changes neither the model nor the training.

| File | Change |
|---|---|
| `feeder/mmfi.py` | Skip `MMFi_action_segments.csv` when it is absent (it is used only for segment units, not frames). |
| `model/model.py` | `feature.device` → `x.device` (`feature` is undefined in `ViT_Pose_Decoder.forward`). |
| `pretrain.py` | Drop `verbose=True` from `LambdaLR` (removed in recent PyTorch). |
| `train_pose.py` | `torch.load(..., weights_only=False)` (PyTorch ≥ 2.6 changed the default). |
| `data/person_in_wifi_3d/process.py` | Save `csi_ap/`, which the feeder reads. The original code that saves it is commented out and does not parse. |

```bash
git clone https://github.com/cseeyangchen/DT-Pose.git && cd DT-Pose
git checkout 2fbbef2
git apply <this repo>/baselines/dtpose/dtpose_compat.patch
```

Set `dataset_root` in `configs/*.yaml` to your MM-Fi folder (default `data/MM-Fi`) and
prepare Person-in-WiFi 3D under `data/person_in_wifi_3d/` as in the DT-Pose README.

## Settings

The splits are the same as ours (`wifihpe/data/mmfi.py`): S2 tests subjects S05, S10, …, S40,
and S3 tests environment E04 (S31–S40). Every pre-training uses only the training subjects of its split.

| Table cell | Pre-training config | Pose config | Export name |
|---|---|---|---|
| P1-S1 | `pre_s1` | `pose_s1` | `dtpose_s1` |
| P1-S2 | `pre_s2` | `pose_s2_own` | `dtpose_s2_own` |
| P1-S3 | `pre_s3` | `pose_s3_own` | `dtpose_s3_own` |
| P2-S1 / P3-S1 | `pre_p2_s1` / `pre_p3_s1` | `pose_p2_s1` / `pose_p3_s1` | `dtpose_p2_s1` / `dtpose_p3_s1` |
| P2-S2 / P3-S2 | `pre_p3_s2` (shared) | `pose_p2_s2` / `pose_p3_s2` | `dtpose_p2_s2` / `dtpose_p3_s2` |
| P2-S3 / P3-S3 | `pre_p3_s3` (shared) | `pose_p2_s3` / `pose_p3_s3` | `dtpose_p2_s3` / `dtpose_p3_s3` |
| P2-S2, P2-S3 with the authors' pre-training setting (supp.) | `pre_p2_s2`, `pre_p2_s3` | `pose_p2_s2a`, `pose_p2_s3a` | `dtpose_p2_s2a`, `dtpose_p2_s3a` |
| Person-in-WiFi 3D, single person | `piw3d_pre` | `piw3d_pose` | `dtpose_piw3d_p1` |

Pre-training runs for 400 epochs, and pose training for 50 epochs (MM-Fi) or 200 epochs
(Person-in-WiFi 3D), as in the official configs. We report the **last epoch**. The official
code also logs the best test epoch, which selects the checkpoint on the test set.

## Running

```bash
# from the patched DT-Pose directory
bash <this repo>/baselines/dtpose/run_all.sh <this repo>/baselines/dtpose <RUNS_ROOT>/dtpose_export
# then, from this repository
python -m scripts.make_tables
```

`export.py` saves the last-epoch test predictions as `<RUNS_ROOT>/dtpose_export/<name>.npz`
(`pred` and `gt` in metres, plus `label`); `scripts/make_tables.py` reads these files.
One pre-training run takes about 17–20 hours on an RTX A5000.
