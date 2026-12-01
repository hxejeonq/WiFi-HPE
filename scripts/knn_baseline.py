"""Training-free CSI nearest-neighbour baseline (kNN).

    python -m scripts.knn_baseline mmfi [P1|P2|P3]
    python -m scripts.knn_baseline piw3d [official|xenv1|xenv2|xenv5]

입력 = 모델과 같은 CSI 텐서 (MM-Fi 진폭 min-max 3x10x114, PiW3D 진폭 9x20x30) 를 펴서 L2 거리.
예측:
  kNN-1   : 가장 가까운 train 프레임의 GT 그대로
  kNN-k   : k 개 이웃 GT 평균 (골반 위치·자세 모두)   <- 정직 1:1 (출력 1개)
  PiW3D 공식 규약: 이웃 프레임 100 개의 사람들을 예측 집합으로 (best-of-100 과 같은 조건)
train 은 모델과 같게 보정셋을 뗀 train (MM-Fi calib_split 10%, PiW3D 시간 구간 10%).
1:1 의 k 는 보정셋 MPJPE 로 KS 중에서 고른다. 결과: cal_knn{k} = 보정셋 점수, k_sel, knn_sel = 고른 k 의 test 점수.
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from wifihpe import config as cfg
from wifihpe import metrics

HERE = os.path.join(cfg.RUNS_ROOT, 'knn_baseline')   # summary_*.json 출력 위치 (report.py 가 읽음)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
KS = (1, 5, 10, 20, 50, 100, 200)


def load(ds, bs=1024):
    X, Y = [], []
    for csi, kp, *_ in DataLoader(ds, batch_size=bs, shuffle=False):
        X.append(csi.reshape(len(csi), -1).half())
        Y.append(kp.numpy())
    return torch.cat(X), np.concatenate(Y)


@torch.no_grad()
def topk_idx(Xtr, Xte, k):
    Xtr = Xtr.to(DEV).float()
    tr2 = (Xtr ** 2).sum(1)
    out = []
    for i in range(0, len(Xte), 2048):
        q = Xte[i:i + 2048].to(DEV).float()
        d = (q ** 2).sum(1, keepdim=True) - 2 * q @ Xtr.T + tr2[None]
        out.append(d.topk(k, dim=1, largest=False).indices.cpu())
    return torch.cat(out).numpy()


def pose_metrics(gt, pred, K, C, root, stride=1):
    """gt, pred (N, K*C) 1인. -> dict MPJPE / root / rr / PA (mm)"""
    g = gt.reshape(len(gt), K, C)[..., :3]
    p = pred.reshape(len(pred), K, C)[..., :3]
    mp = np.linalg.norm(p - g, axis=-1).mean(1)
    rt = np.linalg.norm(p[:, root] - g[:, root], axis=-1)
    rr = np.linalg.norm((p - p[:, root:root + 1]) - (g - g[:, root:root + 1]), axis=-1).mean(1)
    pa = [metrics.compute_pa_mpjpe(gg.reshape(-1), pp.reshape(-1), dims=3, num_keypoints=K)
          for gg, pp in zip(g[::stride], p[::stride])]
    return {'mpjpe': float(mp.mean()), 'root': float(rt.mean()), 'rr': float(rr.mean()),
            'pa': float(np.nanmean(pa))}


def run_mmfi(proto='P1'):
    from wifihpe.data import mmfi
    res = {}
    K, C = mmfi.NUM_KEYPOINTS, 4
    for sp in ('S1', 'S2', 'S3'):
        tr_form, va_form = mmfi.split_subjects(proto, sp)
        tr_form, ca_form = mmfi.calib_split(tr_form, 0.1)
        Xtr, Ytr = load(mmfi.MMFiDataset(cfg.MMFI_ROOT, tr_form, verbose=False))
        Xte, Yte = load(mmfi.MMFiDataset(cfg.MMFI_ROOT, va_form, verbose=False))
        Xca, Yca = load(mmfi.MMFiDataset(cfg.MMFI_ROOT, ca_form, verbose=False))
        Ytr, Yte, Yca = Ytr[:, 0], Yte[:, 0], Yca[:, 0]
        idx = topk_idx(Xtr, Xte, max(KS))
        idx_ca = topk_idx(Xtr, Xca, max(KS))
        res[sp] = {}
        for k in KS:
            pred = Ytr[idx[:, :k]].mean(1)
            res[sp][f'knn{k}'] = pose_metrics(Yte, pred, K, C, mmfi.ROOT_JOINT, stride=3)
            res[sp][f'cal_knn{k}'] = pose_metrics(Yca, Ytr[idx_ca[:, :k]].mean(1), K, C, mmfi.ROOT_JOINT, stride=3)
        k_sel = min(KS, key=lambda k: res[sp][f'cal_knn{k}']['mpjpe'])
        res[sp]['k_sel'] = k_sel
        res[sp]['knn_sel'] = res[sp][f'knn{k_sel}']
        mean_pose = np.repeat(Ytr.mean(0, keepdims=True), len(Yte), 0)
        res[sp]['const'] = pose_metrics(Yte, mean_pose, K, C, mmfi.ROOT_JOINT, stride=3)
        print(sp, {k: {m: round(v, 1) for m, v in d.items()} for k, d in res[sp].items() if isinstance(d, dict)}, 'k_sel', res[sp]['k_sel'], flush=True)
    return res


def run_piw3d(split='official'):
    from wifihpe.data import piw3d
    res = {}
    K, C = piw3d.NUM_KEYPOINTS, 4
    for persons in ('1', '12', '123'):
        P = piw3d.parse_persons(persons)
        sp = piw3d.make_split(cfg.PIW3D_ROOT, split, P)
        tr, ca = piw3d.calib_split(cfg.PIW3D_ROOT, sp['train'], 0.1, mode='time' if split == 'official' else 'sequence')
        dtr = piw3d.PiW3DDataset(cfg.PIW3D_ROOT, tr, num_persons=max(P), verbose=False)
        dca = piw3d.PiW3DDataset(cfg.PIW3D_ROOT, ca, num_persons=max(P), verbose=False)
        dte = piw3d.PiW3DDataset(cfg.PIW3D_ROOT, sp['val'], num_persons=max(P), verbose=False)
        Xtr, Ytr = load(dtr)
        Xte, Yte = load(dte)
        idx = topk_idx(Xtr, Xte, max(max(KS), 100))
        r = {}
        present_te = Yte[..., 3::4].max(-1) > 0                       # (N, P)
        present_tr = Ytr[..., 3::4].max(-1) > 0
        if persons == '1':
            Xca, Yca = load(dca)
            idx_ca = topk_idx(Xtr, Xca, max(KS))
            for k in KS:
                pred = Ytr[idx[:, :k], 0].mean(1)
                r[f'knn{k}'] = pose_metrics(Yte[:, 0], pred, K, C, piw3d.ROOT_JOINT)
                r[f'cal_knn{k}'] = pose_metrics(Yca[:, 0], Ytr[idx_ca[:, :k], 0].mean(1), K, C, piw3d.ROOT_JOINT)
            r['k_sel'] = min(KS, key=lambda k: r[f'cal_knn{k}']['mpjpe'])
            r['knn_sel'] = r[f"knn{r['k_sel']}"]
            # mean pose: the mean training pose for every test frame (no CSI)
            mean_pose = np.repeat(Ytr[:, 0].mean(0, keepdims=True), len(Yte), 0)
            r['const'] = pose_metrics(Yte[:, 0], mean_pose, K, C, piw3d.ROOT_JOINT)
        # Random-100 (no CSI): for every test frame, the people of 100 random training frames, provided protocol.
        rand = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            v = []
            for n in range(len(Yte)):
                g = Yte[n][present_te[n]].reshape(-1, K, C)[..., :3]
                js = rng.choice(len(Ytr), 100, replace=False)
                cand = np.concatenate([Ytr[j][present_tr[j]].reshape(-1, K, C)[..., :3] for j in js])
                v.append(piw3d.official_mpjpe(g, cand))
            rand.append(float(np.mean(v)))
        r['random100_official'] = rand
        # 정직 1:1 다인: 가장 가까운 프레임의 슬롯 (골반 x 순서) 을 그대로 / 공식: 이웃 100 프레임의 사람 전부
        hon, off_k = [], {1: [], 5: [], 20: [], 100: []}
        for n in range(len(Yte)):
            g = Yte[n][present_te[n]].reshape(-1, K, C)[..., :3]
            nb = idx[n, 0]
            pr = Ytr[nb].reshape(-1, K, C)[..., :3]
            m = min(len(g), present_tr[nb].sum())
            if m == len(g):
                hon.append(np.linalg.norm(pr[:m] - g, axis=-1).mean())
            for k in off_k:
                cand = np.concatenate([Ytr[j][present_tr[j]].reshape(-1, K, C)[..., :3] for j in idx[n, :k]])
                off_k[k].append(piw3d.official_mpjpe(g, cand))
        r['nn1_slot_honest'] = float(np.mean(hon)) if hon else None
        r['nn1_slot_honest_coverage'] = len(hon) / len(Yte)
        for k, v in off_k.items():
            r[f'official_nb{k}'] = float(np.mean(v))
        res[persons] = r
        print(persons, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                        if not isinstance(v, dict)}, flush=True)
        if persons == '1':
            print('   1P kNN-k:', {k: {m: round(x, 1) for m, x in d.items()} for k, d in r.items() if isinstance(d, dict)}, flush=True)
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Training-free CSI kNN baseline')
    ap.add_argument('dataset', choices=['mmfi', 'piw3d'])
    ap.add_argument('split', nargs='?', default='official',
                    help='mmfi: P1 | P2 | P3 (protocol), piw3d: official | xenv1 | xenv2 | xenv5')
    a = ap.parse_args()
    which, split = a.dataset, a.split
    if which == 'mmfi':
        out = run_mmfi('P1' if split == 'official' else split)
    else:
        out = run_piw3d(split)
    name = which if split in ('official', 'P1') else f'{which}_{split}'
    os.makedirs(HERE, exist_ok=True)
    json.dump(out, open(os.path.join(HERE, f'summary_{name}.json'), 'w', encoding='utf-8'), indent=1)
