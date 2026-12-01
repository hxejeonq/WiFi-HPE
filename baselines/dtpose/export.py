"""Export the last-epoch test predictions of a DT-Pose run for scripts.make_tables.

Run from the DT-Pose code directory after train_pose.py has finished:

    python export.py mmfi-csi protocol1-s3 DT-Pose-pres3 dtpose_s3_own --out <RUNS_ROOT>/dtpose_export

Writes <out>/<name>.npz with pred, gt (metres) and label, read by scripts/make_tables.py.
"""

import argparse
import os

import numpy as np

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset', help='mmfi-csi | person-in-wifi-3d (dataset_name in the config)')
    ap.add_argument('setting', help='setting in the pose config, e.g. protocol1-s3 or one-person')
    ap.add_argument('experiment', help='experiment_name in the pose config, e.g. DT-Pose-pres3')
    ap.add_argument('name', help='output name expected by make_tables, e.g. dtpose_s3_own')
    ap.add_argument('--out', default='dtpose_export')
    args = ap.parse_args()

    src = os.path.join('features', args.dataset, args.setting, 'pose_pretrain', args.experiment, 'test_feature.npz')
    d = np.load(src, allow_pickle=True)
    os.makedirs(args.out, exist_ok=True)
    dst = os.path.join(args.out, f'{args.name}.npz')
    np.savez(dst, pred=d['pred_pose'], gt=d['gt_pose'], label=d['label'])
    err = float(np.linalg.norm(d['pred_pose'] - d['gt_pose'], axis=-1).mean())
    print(f'{dst}  pred {d["pred_pose"].shape}  MPJPE {err * 1000:.1f} mm')
