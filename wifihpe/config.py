"""Paths and run settings shared by every script.

Paths can be moved with environment variables (defaults are data/ and runs/ in the repository):

    DATASETS_ROOT=/data/csi     # holds MM-Fi/ and Person-in-WiFi-3D/
    MMFI_ROOT=...               # overrides <DATASETS_ROOT>/MM-Fi
    PIW3D_ROOT=...              # overrides <DATASETS_ROOT>/Person-in-WiFi-3D/wifi_dataset
    RUNS_ROOT=/scratch/runs     # checkpoints, codebooks and results

Run settings that change the run directory name (so that different settings never share a checkpoint):

    POSE_TOPK=5                 # hypotheses per person (all paper results use 5; 1 for direct regression)
    POSE_RUN_TAG=sslhardcal_s0  # free-form tag
"""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent      # <repo>/wifihpe
REPO_ROOT = PACKAGE_DIR.parent

DATASETS_ROOT = Path(os.environ.get('DATASETS_ROOT', os.path.join(REPO_ROOT, 'data'))).expanduser()
RUNS_ROOT = Path(os.environ.get('RUNS_ROOT', os.path.join(REPO_ROOT, 'runs'))).expanduser()

#   MM-Fi              : <root>/E0{1..4}/S{01..40}/A{01..27}/{ground_truth.npy, wifi-csi/}
#   Person-in-WiFi 3D  : <root>/{train_data,test_data}/{csi,keypoint,*_data_list.txt}
MMFI_ROOT = os.environ.get('MMFI_ROOT', os.path.join(DATASETS_ROOT, 'MM-Fi'))
PIW3D_ROOT = os.environ.get('PIW3D_ROOT', os.path.join(DATASETS_ROOT, 'Person-in-WiFi-3D', 'wifi_dataset'))

# =====================================================================
# Run settings (part of the run directory name)
# =====================================================================
POSE_TOPK = int(os.environ.get('POSE_TOPK', 1))
RUN_TAG = os.environ.get('POSE_RUN_TAG', '')

# A joint is valid when its confidence exceeds KP_VALID_CONF_THRESH and it is not at the origin.
KP_VALID_CONF_THRESH = 0.05
KP_EPS = 1e-6
INTERP_CONF = 0.5       # confidence marker of filled-in joints (valid for the target mask only)
MIN_VALID_KP = 5        # a pose with fewer valid joints is ignored

# =====================================================================
# Output directories
# =====================================================================
POSE_OUTPUT_ROOT = os.path.join(RUNS_ROOT, 'outputs')
OUTPUT_GROUPS = (('mmfi_', 'mmfi'), ('piw3d_', 'piw3d'))


def run_suffix(tag=None):
    """Run directory suffix from POSE_TOPK and POSE_RUN_TAG, e.g. '_tcn_k5_e600cal_s0'."""
    parts = ['tcn']
    if POSE_TOPK != 1:
        parts.append(f'k{POSE_TOPK}')
    t = RUN_TAG if tag is None else tag
    if t:
        parts.append(str(t))
    return ('_' + '_'.join(parts)) if parts else ''


def run_output_path(name):
    """Run name -> <RUNS_ROOT>/outputs/<mmfi|piw3d>/<name>."""
    for prefix, group in OUTPUT_GROUPS:
        if name.startswith(prefix):
            return os.path.join(POSE_OUTPUT_ROOT, group, name)
    return os.path.join(POSE_OUTPUT_ROOT, name)


def pose_output_dir(run_dir, create=True):
    """Directory of one training run (checkpoints, calibration split). An absolute path is used as is."""
    path = run_dir if os.path.isabs(run_dir) else run_output_path(run_dir)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def test_output_dir(name, run_dir, create=True):
    """Results of one evaluation: <run dir>/tests/<name>."""
    n = name.strip()
    for bad in ('/', '\\', '..'):
        if bad in n:
            raise ValueError(f'evaluation name must not contain {bad!r}: {n!r}')
    path = os.path.join(pose_output_dir(run_dir, create=create), 'tests', n)
    if create:
        os.makedirs(path, exist_ok=True)
    return path
