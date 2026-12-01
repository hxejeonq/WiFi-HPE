"""불확실성 비교: 우리 분포 vs MC dropout vs 앙상블.

    python -m scripts.uncertainty mmfi --split S1 --tags sslhardcal_s0 sslhardcal_s1 sslhardcal_s2
    python -m scripts.uncertainty piw3d --split official --frames 9 --tags e600cal_s0 e600cal_s1 e600cal_s2

방법마다 샘플별 (예측 pose μ, 불확실성 u [mm]) 를 내고 같은 지표로 잰다. 1인(슬롯 1개) 전용.

    우리 분포      μ = 전체 기대값 (candidate 전부의 확률 가중평균), u = 그 분포 아래 기대 MPJPE
                   Σ_c w_c · MPJPE(pose_c, μ). 온도는 보정셋 MPJPE 최소 (eval.py 와 같은 격자)
    MC dropout    모델 하나에 TCN dropout 을 켜고 N 번. μ = 평균, u = 평균에서의 평균 MPJPE
    앙상블         seed 들의 μ 평균, u = 멤버들이 평균에서 벗어난 평균 MPJPE
    앙상블+분포    앙상블 μ, u = 멤버 u 평균 + 멤버 퍼짐 (분산 분해의 MPJPE 판)

지표 (test, mm)
    MPJPE          μ 의 절대 MPJPE
    Spearman ρ     u 와 실제 오차의 순위 상관
    AUSE           u 로 큰 것부터 버린 sparsification 곡선 - 오차로 버린 곡선 (낮을수록 좋다)
    AURG           상수 u(버려도 평균 그대로) 곡선 - u 곡선 (높을수록 좋다, 0 = 쓸모 없음)
    MPJPE@cov      u 가 작은 cov 비율만 남겼을 때 MPJPE (선택적 예측)
    ECE (mm)       보정셋에서 오차 ≈ a·u 의 a 를 맞추고 (평균 비), test 를 u 동일 개수 10 구간으로 나눠
                   |구간 평균 a·u − 구간 평균 오차| 의 가중평균. "u 가 mm 단위로 오차를 말해주는가"

속도 때문에 test·보정셋을 고르게 솎는다 (--max-test, --max-calib). 결과는 docs 가 아니라
runs/uncertainty/<이름>.json 에 남기고 report.py 가 표로 만든다.
"""

import argparse
import json
import os
from argparse import Namespace

import numpy as np
import torch
from tqdm import tqdm

from wifihpe import config as cfg
from wifihpe.evaluate import FULL_TEMPS, PoseSpec, calib_dataset, find_checkpoint
from wifihpe.model.model import PoseEstimator

COVERAGES = (0.5, 0.8)


def run_dir_name(args, tag):
    suffix = cfg.run_suffix(tag)
    if args.public == 'mmfi':
        return f'mmfi_{args.protocol}_{args.split}_c{args.num_candidates}{suffix}'
    return (f'piw3d_{args.split}_p1' + (f'_f{args.frames}' if args.frames > 1 else '')
            + f'_c{args.num_candidates}{suffix}')


def test_dataset(args):
    if args.public == 'mmfi':
        from wifihpe.data import mmfi
        _, val_form = mmfi.split_subjects(protocol=args.protocol, split=args.split)
        return mmfi.MMFiDataset(cfg.MMFI_ROOT, val_form, name=f'mmfi/{args.protocol}-{args.split}/val',
                                verbose=False)

    from wifihpe.data import piw3d
    items = piw3d.make_split(cfg.PIW3D_ROOT, args.split, [1])['val']
    return piw3d.PiW3DDataset(cfg.PIW3D_ROOT, items, num_persons=1, name=f'piw3d/{args.split}-p1/val',
                              verbose=False, frames=args.frames)


def preload(ds, spec, max_n, desc):
    """고르게 솎은 샘플을 메모리로. -> (csi (N, ...), gt 좌표 (N, K, d), 유효 관절 (N, K))"""

    idx = np.linspace(0, len(ds) - 1, min(max_n, len(ds))).astype(int)
    csi, xyz, valid = [], [], []

    for i in tqdm(idx, ncols=80, desc=desc):
        c, g, *_ = ds[int(i)]
        g = np.asarray(g)[0]
        v = spec.valid(g)
        if v.sum() < cfg.MIN_VALID_KP:
            continue
        csi.append(torch.as_tensor(c))
        xyz.append(spec.coords(g))
        valid.append(v)

    return torch.stack(csi), np.stack(xyz), np.stack(valid)


def mpjpe(a, b, valid):
    """(..., N, K, d) 끼리 -> (..., N) 유효 관절 평균 거리"""

    d = np.linalg.norm(a - b, axis=-1)
    return (d * valid).sum(-1) / valid.sum(-1)


@torch.no_grad()
def full_dist(model, csi, temps, spec, batch_size, device):
    """전체 기대값 μ 와 분포 아래 기대 MPJPE u 를 온도마다. -> (μ (T, N, K, d), u (T, N))"""

    n, k, d = len(csi), spec.k, spec.d
    mu = np.zeros((len(temps), n, k, d), np.float32)
    u = np.zeros((len(temps), n), np.float32)

    anchor_norm = (model.candidates - model.cand_mean) / model.cand_std           # (C, D)
    c = model.num_candidates

    for s in range(0, n, batch_size):
        x = csi[s:s + batch_size].to(device)
        f = model.features(x)                          # (B, 256)
        b = len(f)

        logits = model.cls_head(f).view(b, c)
        head_in = torch.cat([f.unsqueeze(1).expand(-1, c, -1),
                             anchor_norm.unsqueeze(0).expand(b, -1, -1)], dim=-1)
        pose = model.candidates.unsqueeze(0) + model.delta_head(head_in).view(b, c, -1)
        if model.root_head is not None:
            pose = pose + model.root_offset(f)[:, 0].unsqueeze(1)                # (B, C, D)

        pose = pose.view(b, c, k, spec.c)[..., :d]                               # (B, C, K, d)

        for ti, t in enumerate(temps):
            w = torch.softmax(logits / t, dim=-1)                                # (B, C)
            m = (w[..., None, None] * pose).sum(1)                               # (B, K, d)
            spread = (pose - m.unsqueeze(1)).norm(dim=-1).mean(-1)               # (B, C) 관절 평균
            mu[ti, s:s + b] = m.cpu().numpy()
            u[ti, s:s + b] = (w * spread).sum(-1).cpu().numpy()

    return mu, u


def set_dropout(model, on):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train(on)


def sparsification(u, e, steps=100):
    """u 로 큰 것부터 버린 남은 평균 오차 곡선. -> (steps,)"""

    order = np.argsort(-u, kind='stable')
    e_sorted = e[order]
    n = len(e)
    out = []
    for i in range(steps):
        keep = e_sorted[int(round(i / steps * n)):]
        out.append(keep.mean())
    return np.array(out)


def scores(u, e, u_cal, e_cal):
    from scipy.stats import spearmanr

    curve = sparsification(u, e)
    oracle = sparsification(e, e)
    a = e_cal.mean() / max(u_cal.mean(), 1e-9)

    order = np.argsort(u, kind='stable')
    bins = np.array_split(order, 10)
    ece = sum(len(bi) / len(u) * abs(a * u[bi].mean() - e[bi].mean()) for bi in bins)

    out = {
        'mpjpe': float(e.mean()),
        'spearman': float(spearmanr(u, e).correlation) if u.std() > 0 else 0.0,
        'ause': float((curve - oracle).mean()),
        'aurg': float((e.mean() - curve).mean()),
        'ece_mm': float(ece),
        'scale_a': float(a),
        'u_mean': float(u.mean()),
    }
    for cov in COVERAGES:
        out[f'mpjpe@{int(cov * 100)}'] = float(e[order[:int(round(cov * len(e)))]].mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('public', choices=['mmfi', 'piw3d'])
    ap.add_argument('--split', default='S1')
    ap.add_argument('--protocol', default='P1')
    ap.add_argument('--frames', type=int, default=1)
    ap.add_argument('--tags', nargs='+', required=True, help='seed 별 POSE_RUN_TAG (첫 번째가 MC dropout 기준 모델 하나)')
    ap.add_argument('--mc', type=int, default=20, help='MC dropout 횟수 (0 이면 건너뜀)')
    ap.add_argument('--mc-first', action='store_true', help='MC dropout 을 첫 seed 에서만')
    ap.add_argument('--num-candidates', type=int, default=100)
    ap.add_argument('--max-test', type=int, default=10000)
    ap.add_argument('--max-calib', type=int, default=5000)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--name', default=None, help='결과 파일 이름 (기본: 데이터셋_split)')
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    name = args.name or (f'mmfi_{args.protocol}_{args.split}' if args.public == 'mmfi'
                         else f'piw3d_{args.split}_f{args.frames}')

    models, spec, data = [], None, {}
    for tag in args.tags:
        out_dir = cfg.pose_output_dir(run_dir_name(args, tag), create=False)
        _, ckpt = find_checkpoint(out_dir)
        model = PoseEstimator.load_from_checkpoint(ckpt, map_location=device).to(device).eval()
        assert model.num_persons == 1, '1인 모델만'
        models.append((tag, out_dir, model))
        print(f'[unc] {tag}: {os.path.basename(ckpt)}')

    _, out_dir0, model0 = models[0]
    spec = PoseSpec(model0, unit='mm')

    # 보정셋은 seed 와 무관하게 같다 (calib_split seed=100) -> 첫 런의 것을 쓴다
    cal_args = Namespace(public=args.public, persons='1', frames=args.frames, rx=None)
    data['calib'] = preload(calib_dataset(cal_args, out_dir0), spec, args.max_calib, 'calib')
    data['test'] = preload(test_dataset(args), spec, args.max_test, 'test')
    print(f"[unc] calib {len(data['calib'][0])} / test {len(data['test'][0])} 샘플")

    # 멤버별 결정적 출력 (온도는 보정셋 MPJPE 최소)
    mu, u, temps = {s: [] for s in data}, {s: [] for s in data}, []
    for tag, _, model in models:
        m_c, u_c = full_dist(model, data['calib'][0], FULL_TEMPS, spec, args.batch_size, device)
        ti = int(np.argmin(mpjpe(m_c, data['calib'][1], data['calib'][2]).mean(-1)))
        temps.append(FULL_TEMPS[ti])
        m_t, u_t = full_dist(model, data['test'][0], [FULL_TEMPS[ti]], spec, args.batch_size, device)
        mu['calib'].append(m_c[ti]); u['calib'].append(u_c[ti])
        mu['test'].append(m_t[0]); u['test'].append(u_t[0])
        print(f'[unc] {tag}: T={FULL_TEMPS[ti]:g}')

    def err(split, m):
        return mpjpe(m, data[split][1], data[split][2])

    result = {'dataset': name, 'tags': args.tags, 'temps': temps, 'mc': args.mc,
              'n_test': int(len(data['test'][0])), 'n_calib': int(len(data['calib'][0])), 'methods': {}}

    def add(method, per_member):
        """per_member: [(u_cal, e_cal, u_test, e_test), ...] -> 멤버 평균 ± 표준편차"""
        rows = [scores(ut, et, uc, ec) for uc, ec, ut, et in per_member]
        result['methods'][method] = {
            k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows])),
                'n': len(rows)} for k in rows[0]
        }
        # sparsification 그림용 곡선 (멤버 평균): u 로 버린 것 / 오차로 버린 것 (oracle)
        result.setdefault('curves', {})[method] = {
            'u': np.mean([sparsification(ut, et) for _, _, ut, et in per_member], 0).tolist(),
            'oracle': np.mean([sparsification(et, et) for _, _, _, et in per_member], 0).tolist(),
        }
        r = result['methods'][method]
        print(f"[unc] {method:14s} MPJPE {r['mpjpe']['mean']:.1f}  ρ {r['spearman']['mean']:.3f}  "
              f"AUSE {r['ause']['mean']:.1f}  AURG {r['aurg']['mean']:.1f}  ECE {r['ece_mm']['mean']:.1f}  "
              f"@50 {r['mpjpe@50']['mean']:.1f}")

    # 1) 우리 분포 (멤버 각각)
    add('ours', [(u['calib'][i], err('calib', mu['calib'][i]), u['test'][i], err('test', mu['test'][i]))
                 for i in range(len(models))])

    # 2) MC dropout
    if args.mc > 0:
        members = models[:1] if args.mc_first else models
        rows = []
        for (tag, _, model), t in zip(members, temps):
            set_dropout(model, True)
            per = {}
            for split in data:
                passes = np.stack([full_dist(model, data[split][0], [t], spec, args.batch_size, device)[0][0]
                                   for _ in tqdm(range(args.mc), ncols=80, desc=f'mc {tag} {split}')])
                m = passes.mean(0)
                per[split] = (mpjpe(passes, m[None], data[split][2]).mean(0), err(split, m))
            set_dropout(model, False)
            rows.append((*per['calib'], *per['test']))
        add('mc_dropout', rows)

    # 3) 앙상블 (seed 2개 이상)
    if len(models) > 1:
        rows, rows_tot = [], []
        per, per_tot = {}, {}
        for split in data:
            stack = np.stack(mu[split])                                   # (M, N, K, d)
            m = stack.mean(0)
            spread = mpjpe(stack, m[None], data[split][2]).mean(0)
            per[split] = (spread, err(split, m))
            per_tot[split] = (spread + np.mean(u[split], axis=0), err(split, m))
        add('ensemble', [(*per['calib'], *per['test'])])
        add('ensemble+dist', [(*per_tot['calib'], *per_tot['test'])])

    os.makedirs(os.path.join(cfg.RUNS_ROOT, 'uncertainty'), exist_ok=True)
    path = os.path.join(cfg.RUNS_ROOT, 'uncertainty', f'{name}.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(f'[unc] -> {path}')


if __name__ == '__main__':
    main()
