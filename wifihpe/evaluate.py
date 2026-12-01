"""Evaluate a checkpoint trained by scripts.train on its test split.

    POSE_TOPK=5 POSE_RUN_TAG=sslhardcal_s0 python -m scripts.evaluate --public mmfi --protocol P1 --split-mmfi S2 --name test
    POSE_TOPK=5 POSE_RUN_TAG=e600cal_s0 python -m scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --name test

The run directory is found from the same arguments and environment variables as scripts.train.
Units are mm.

The output is the full expectation: the probability-weighted mean over the whole codebook
(model.full_expectation). Its temperature T is selected on the calibration split
(calib_form.json written by scripts.train --calib-frac) and is 2.0 when there is no calibration split.

Written to <run dir>/tests/<name>/metrics_val.json:
    full_mpjpe, full_pa_mpjpe     one-to-one MPJPE / PA-MPJPE
    full_root_err, full_rr_mpjpe  root error / root-relative MPJPE
    piw3d_official_full           Person-in-WiFi 3D provided protocol (greedy nearest prediction per
    piw3d_official_topk           ground-truth person, extra predictions not penalised) for our output
                                  and for the top-k hypotheses
    full_temp, full_temp_table    selected T and the calibration MPJPE of every T

`--save-pred DIR` writes the predictions for scripts.evaluate_protocol (Hungarian 1:1, R1).
"""

import argparse
import json
import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wifihpe import config as cfg
from wifihpe import metrics
from wifihpe.model.model import PoseEstimator

FULL_TEMPS = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
PIW_K = (1, 5, 20, 100)     # hypotheses per person under the provided protocol (PETR outputs 100)


class PoseSpec:
    """Pose layout of a checkpoint: k joints x c channels, d coordinates, root joint."""

    def __init__(self, model, unit='mm'):
        self.k = int(model.hparams.num_keypoints)
        self.c = int(model.pose_channels)
        self.d = int(model.dims)
        self.root = model.root_joint
        self.unit = unit

    def coords(self, pose):
        return np.asarray(pose).reshape(self.k, self.c)[:, :self.d]

    def valid(self, pose):
        return metrics.joint_valid_mask(pose, dims=self.d, num_keypoints=self.k)[0]

    def kw(self):
        return {'dims': self.d, 'num_keypoints': self.k}


def find_checkpoint(output_dir):
    """-> (score, path) of the checkpoint with the lowest selection score in its file name."""

    def score(path):
        name = os.path.basename(path)
        for key in ("val_mpjpe=", "val_mpjpe_full="):
            if key in name:
                try:
                    return float(name.split(key)[1].replace(".ckpt", ""))
                except ValueError:
                    return None
        return None

    scored = [(score(p), p) for p in glob(os.path.join(output_dir, "*.ckpt"))]
    scored = [(m, p) for m, p in scored if m is not None]

    if not scored:
        raise FileNotFoundError(f"체크포인트가 없다: {output_dir}")

    return min(scored)


@torch.no_grad()
def hypotheses(model, f, k):
    """top-k codebook entries of each person, decoded with their residuals. -> (B, k, P, D)"""

    b, p = f.size(0), model.num_persons
    logits = model.cls_head(f).view(b, p, model.num_candidates)
    topi = logits.topk(min(k, model.num_candidates), dim=-1).indices          # (B, P, k)

    out = []
    for j in range(topi.size(-1)):
        anchor = model.candidates[topi[..., j]]                                # (B, P, D)
        anchor_norm = (anchor - model.cand_mean) / model.cand_std
        delta = model.delta_head(
            torch.cat([f, anchor_norm.flatten(start_dim=1)], dim=-1)
        ).view(b, p, model.pose_dim)
        out.append(anchor + delta + model.root_offset(f))

    return torch.stack(out, dim=1)


def calib_dataset(args, output_dir, verbose=True):
    """Calibration split held out by scripts.train (not used for training or scoring). None if absent."""

    say = print if verbose else (lambda *a, **k: None)
    calib_path = os.path.join(output_dir, 'calib_form.json')

    if not os.path.exists(calib_path):
        return None

    with open(calib_path, encoding='utf-8') as fh:
        saved = json.load(fh)

    if args.public == 'mmfi':
        from wifihpe.data import mmfi

        say(f"[calib] 보정셋 = train 에서 뗀 {sum(map(len, saved.values()))} 시퀀스")
        return mmfi.MMFiDataset(cfg.MMFI_ROOT, saved, name='mmfi/calib', verbose=False)

    from wifihpe.data import piw3d

    items = [tuple(x) for x in saved['calib_items']]
    say(f"[calib] 보정셋 = train 에서 뗀 {len(items)} 프레임")
    return piw3d.PiW3DDataset(cfg.PIW3D_ROOT, items, num_persons=max(piw3d.parse_persons(args.persons)),
                              name='piw3d/calib', verbose=False,
                              frames=args.frames, rx=getattr(args, 'rx', None))


@torch.no_grad()
def pick_full_temp(model, ds, spec, device, batch_size, max_samples=20000):
    """T with the lowest full-expectation MPJPE on the calibration split. -> (T, {T: MPJPE})"""

    if len(ds) > max_samples:
        ds = torch.utils.data.Subset(ds, np.linspace(0, len(ds) - 1, max_samples).astype(int))

    err = {t: [] for t in FULL_TEMPS}

    for csi, gt_pose, *_ in tqdm(DataLoader(ds, batch_size=batch_size, shuffle=False),
                                 ncols=80, desc='full-T'):
        feat = model.features(csi.to(device))
        gt = gt_pose.numpy()

        for t in FULL_TEMPS:
            full = model.full_expectation(feat, t).cpu().numpy()

            for b in range(len(gt)):
                for p in range(gt.shape[1]):
                    v = spec.valid(gt[b, p])
                    if v.sum() < cfg.MIN_VALID_KP:
                        continue
                    err[t].append(metrics.compute_mpjpe(gt[b, p], full[b, p], mask=v, **spec.kw()))

    table = {t: float(np.mean(e)) for t, e in err.items() if e}

    return min(table, key=table.get), table


@torch.no_grad()
def dump_pred(model, ds, spec, device, batch_size, full_t, path):
    """Prediction file for scripts.evaluate_protocol (R1): one full-expectation pose per slot.

    The model has no presence head, so every score is 1. Ground-truth slots need at least
    MIN_VALID_KP valid joints; missing joints are NaN.
    """
    from wifihpe import protocol

    gt, gt_f, pred, pred_f = [], [], [], []
    frame = 0

    for csi, gt_pose, *_ in tqdm(DataLoader(ds, batch_size=batch_size, shuffle=False),
                                 ncols=80, desc='pred'):
        full = model.full_expectation(model.features(csi.to(device)), full_t).cpu().numpy()   # (B, P, D)
        g_all = gt_pose.numpy()

        for b in range(len(g_all)):
            for p in range(g_all.shape[1]):
                pred.append(spec.coords(full[b, p]))
                pred_f.append(frame)

                v = spec.valid(g_all[b, p])
                if v.sum() < cfg.MIN_VALID_KP:
                    continue
                g = spec.coords(g_all[b, p]).astype(np.float64)
                g[~v] = np.nan
                gt.append(g)
                gt_f.append(frame)
            frame += 1

    protocol.save_pred(path, gt, gt_f, pred, pred_f, n_frames=frame)
    print(f"[saved] {path} (프레임 {frame}, GT {len(gt)}, 예측 {len(pred)})")


def main():
    ap = argparse.ArgumentParser(description='Evaluate a scripts.train checkpoint on its test split')
    ap.add_argument('--public', required=True, choices=['mmfi', 'piw3d'])
    ap.add_argument('--protocol', default='P1', help='MM-Fi action subset: P1 | P2 | P3')
    ap.add_argument('--split-mmfi', default='S1', choices=['S1', 'S2', 'S3'])
    ap.add_argument('--split-piw3d', default='official',
                    help='Person-in-WiFi 3D split: official | xenv1 | xenv2 | xenv5 | xrec0..4')
    ap.add_argument('--persons', default='1', help='Person-in-WiFi 3D person subset (as in scripts.train): 1 | 12 | 123')
    ap.add_argument('--frames', type=int, default=1, help='Person-in-WiFi 3D input frames (as in scripts.train)')
    ap.add_argument('--rx', type=lambda v: tuple(int(c) for c in v), default=None,
                    help='Person-in-WiFi 3D receivers (as in scripts.train)')
    ap.add_argument('--num-candidates', type=int, default=100, help='codebook size (as in scripts.train)')
    ap.add_argument('--ckpt', default=None,
                    help='checkpoint (default: the one selected during training). A bare file name is looked up in the run directory')
    ap.add_argument('--full-temp', type=float, default=None,
                    help='temperature T of the full expectation (default: selected on the calibration split)')
    ap.add_argument('--name', default=None, help='results go to <run dir>/tests/<name>/')
    ap.add_argument('--save', metavar='DIR', default=None, help='results directory (overrides --name)')
    ap.add_argument('--save-pred', metavar='DIR', default=None,
                    help='write pred_val.npz (+ pred_calib.npz) for scripts.evaluate_protocol')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--limit', type=int, default=None, help='evaluate only the first N test samples')
    args = ap.parse_args()

    if args.public == 'mmfi':
        run_dir = f'mmfi_{args.protocol}_{args.split_mmfi}_c{args.num_candidates}{cfg.run_suffix()}'
    else:
        run_dir = (f'piw3d_{args.split_piw3d}_p{args.persons}'
                   + (f'_f{args.frames}' if args.frames > 1 else '')
                   + (f"_rx{''.join(map(str, args.rx))}" if args.rx else '')
                   + f'_c{args.num_candidates}{cfg.run_suffix()}')

    if args.save is None and args.name:
        args.save = cfg.test_output_dir(args.name, run_dir=run_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = cfg.pose_output_dir(run_dir, create=False)

    if args.ckpt:
        ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(output_dir, args.ckpt)
        if not os.path.exists(ckpt):
            raise SystemExit(f"체크포인트가 없다: {ckpt}")
    else:
        _, ckpt = find_checkpoint(output_dir)

    print(f"[eval] checkpoint {os.path.basename(ckpt)}, device {device}")

    # ---------------- data ----------------
    if args.public == 'mmfi':
        from wifihpe.data import mmfi

        _, val_form = mmfi.split_subjects(protocol=args.protocol, split=args.split_mmfi)
        dataset = mmfi.MMFiDataset(cfg.MMFI_ROOT, val_form, name=f'mmfi/{args.protocol}-{args.split_mmfi}/val')
        dataset_name = f'MM-Fi {args.protocol}-{args.split_mmfi}'
    else:
        from wifihpe.data import piw3d

        persons = piw3d.parse_persons(args.persons)
        items = piw3d.make_split(cfg.PIW3D_ROOT, args.split_piw3d, persons)['val']
        dataset = piw3d.PiW3DDataset(cfg.PIW3D_ROOT, items, num_persons=max(persons),
                                     name=f'piw3d/{args.split_piw3d}-p{args.persons}/val',
                                     frames=args.frames, rx=args.rx)
        dataset_name = f'Person-in-WiFi 3D {args.split_piw3d} p{args.persons}'

    if args.limit:
        dataset = torch.utils.data.Subset(dataset, range(min(args.limit, len(dataset))))

    print(f"[eval] {dataset_name}, samples {len(dataset)}")

    model = PoseEstimator.load_from_checkpoint(ckpt, map_location=device)
    model.to(device).eval()

    spec = PoseSpec(model)

    # ---------------- temperature of the full expectation ----------------
    calib_ds = calib_dataset(args, output_dir)
    full_table = None

    if args.full_temp is not None:
        full_t, full_src = args.full_temp, '--full-temp'
    elif calib_ds is not None:
        full_t, full_table = pick_full_temp(model, calib_ds, spec, device, args.batch_size)
        full_src = 'calibration split'
        print("[full-T] " + "  ".join(f"T={t:g}: {v:.2f}" for t, v in full_table.items()))
    else:
        full_t, full_src = 2.0, 'default (no calibration split)'

    print(f"[eval] full expectation T={full_t:g} ({full_src})")

    # ---------------- evaluation ----------------
    full_mpjpe, full_pa, full_root, full_rr = [], [], [], []
    piw_k = [k for k in PIW_K if k <= model.num_candidates] if args.public == 'piw3d' else []
    piw_off_full, piw_off_bok = [], {k: [] for k in piw_k}
    n_skip = 0
    kw = spec.kw()

    for csi, gt_pose, *_ in tqdm(DataLoader(dataset, batch_size=args.batch_size, shuffle=False), ncols=80):
        with torch.no_grad():
            f = model.features(csi.to(device))
            full_poses = model.full_expectation(f, full_t).cpu().numpy()          # (B, P, D)
            hyp = hypotheses(model, f, max(piw_k)).cpu().numpy() if piw_k else None   # (B, k, P, D)

        gt = gt_pose.numpy()                                                      # (B, P, D)
        slot_valid = np.zeros(gt.shape[:2], dtype=bool)

        for b in range(len(gt)):
            for p in range(gt.shape[1]):
                valid = spec.valid(gt[b, p])
                if valid.sum() < cfg.MIN_VALID_KP:
                    n_skip += 1
                    continue
                slot_valid[b, p] = True

                g, fp = gt[b, p], full_poses[b, p]
                full_mpjpe.append(metrics.compute_mpjpe(g, fp, mask=valid, **kw))
                pa = metrics.compute_pa_mpjpe(g, fp, mask=valid, **kw)
                if pa == pa:
                    full_pa.append(pa)

                if spec.root is not None:
                    gv, fv = spec.coords(g), spec.coords(fp)
                    full_root.append(float(np.linalg.norm(fv[spec.root] - gv[spec.root])))
                    full_rr.append(float(np.linalg.norm(
                        (fv - fv[spec.root]) - (gv - gv[spec.root]), axis=-1
                    )[valid].mean()))

        # provided protocol of Person-in-WiFi 3D (per frame)
        if piw_k:
            for b in range(len(gt)):
                if not slot_valid[b].any():
                    continue
                real = gt[b][slot_valid[b]].reshape(-1, spec.k, spec.c)[..., :spec.d]
                piw_off_full.append(piw3d.official_mpjpe(
                    real, full_poses[b].reshape(-1, spec.k, spec.c)[..., :spec.d]))
                for k in piw_k:
                    piw_off_bok[k].append(piw3d.official_mpjpe(
                        real, hyp[b, :k].reshape(-1, spec.k, spec.c)[..., :spec.d]))

    if not full_mpjpe:
        raise SystemExit("잴 수 있는 샘플이 하나도 없다")

    result = {
        'dataset': dataset_name,
        'checkpoint': os.path.basename(ckpt),
        'n_slots': len(full_mpjpe),
        'n_skipped': n_skip,
        'unit': spec.unit,
        'full_temp': float(full_t),
        'full_temp_source': full_src,
        'full_temp_table': full_table,
        'full_mpjpe': float(np.mean(full_mpjpe)),
        'full_pa_mpjpe': float(np.mean(full_pa)) if full_pa else None,
        'full_root_err': float(np.mean(full_root)) if full_root else None,
        'full_rr_mpjpe': float(np.mean(full_rr)) if full_rr else None,
        'piw3d_official_full': float(np.mean(piw_off_full)) if piw_off_full else None,
        'piw3d_official_topk': (
            {str(k): float(np.mean(v)) for k, v in piw_off_bok.items()} if piw_off_full else None
        ),
    }

    print(f"\n[{dataset_name}] {len(full_mpjpe)} 슬롯" + (f" (유효 관절 부족 {n_skip})" if n_skip else ""))
    for key in ('full_mpjpe', 'full_pa_mpjpe', 'full_root_err', 'full_rr_mpjpe', 'piw3d_official_full'):
        if result[key] is not None:
            print(f"  {key:20s} {result[key]:8.2f}")
    if result['piw3d_official_topk']:
        print("  piw3d_official_topk  " + "  ".join(f"k={k}: {v:.2f}" for k, v in result['piw3d_official_topk'].items()))

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        path = os.path.join(args.save, 'metrics_val.json')
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print(f"[saved] {path}")

    if args.save_pred:
        os.makedirs(args.save_pred, exist_ok=True)
        dump_pred(model, dataset, spec, device, args.batch_size, full_t,
                  os.path.join(args.save_pred, "pred_val.npz"))
        if calib_ds is not None:
            dump_pred(model, calib_ds, spec, device, args.batch_size, full_t,
                      os.path.join(args.save_pred, "pred_calib.npz"))


if __name__ == '__main__':
    main()
