"""본표 전체를 한 명령으로 (제안 평가 방식).

    python -m scripts.make_tables                    # 화면에 markdown
    python -m scripts.make_tables --out TABLES.md

이미 돈 평가 결과만 모은다 (다시 학습·평가하지 않는다):

    우리 모델      runs/outputs/<그룹>/<run>/tests/test/metrics_val.json  (eval.py --name)
    학습 없는 기준선 runs/knn_baseline/summary_*.json                         (knn.py)
    불확실성        runs/uncertainty/*.json                                  (uncertainty.py)
    DT-Pose 재현    runs/dtpose_export/*.npz (마지막 epoch 예측, pred/gt m 단위)

규칙: 1:1 을 주지표로, best-of-K 는 같은 K 의 입력 없는 기준선과 같이,
새 환경 split 병기, checkpoint·온도는 보정셋, seed 3 회 평균 ± 표준편차, MPJPE 를 root / 골반 기준 / PA 로 분해.
"""

import argparse
import json
import os
from glob import glob

import numpy as np

from wifihpe import config as cfg

OUT = os.path.join(cfg.RUNS_ROOT, 'outputs')
KNN = os.path.join(cfg.RUNS_ROOT, 'knn_baseline')
UNC = os.path.join(cfg.RUNS_ROOT, 'uncertainty')
DTP = os.path.join(cfg.RUNS_ROOT, 'dtpose_export')

# DT-Pose 재현 예측 파일. P1 S2/S3 는 자기 split 으로 사전학습한 것 (_own),
# P2/P3 S2/S3 는 P3 train 피험자로 한 사전학습을 같이 쓴다
DTP_FILES = {('P1', 'S1'): 'dtpose_s1', ('P1', 'S2'): 'dtpose_s2_own', ('P1', 'S3'): 'dtpose_s3_own'}
DTP_FILES.update({(p, s): f'dtpose_{p.lower()}_{s.lower()}' for p in ('P2', 'P3') for s in ('S1', 'S2', 'S3')})

# 다른 곳에서 잰 참고값 (출처를 같이 적는다)
REF = {
    # PiW3D single-person mean pose (1:1) / Random-100 without CSI (provided protocol, mean of seeds 0-2).
    # scripts.knn_baseline piw3d <split> recomputes both: keys '1'.const and <persons>.random100_official.
    # The xenv Random-100 values here were measured on every fifth test frame; the full test set differs by < 1 mm.
    'piw3d_const': {'official': None, 'xenv1': 784, 'xenv2': 1027, 'xenv5': 1039},
    'piw3d_random100': {'official': 130.0, 'xenv1': 310, 'xenv2': 277, 'xenv5': 323},
    # 문헌 공식 규약 1P 수치 (1인 전용 모델이 아니라 전체 모델의 1인 부분) - 원 논문 / WiFi-JEPA / WiSPER
    'piw3d_lit': {'Person-in-WiFi 3D': 91.7, 'WiFi-JEPA': 76.8, 'WiSPER': 49.4},
}


def load(run_glob, test_name):
    rows = []
    for d in sorted(glob(os.path.join(OUT, '*', run_glob))):
        p = os.path.join(d, 'tests', test_name, 'metrics_val.json')
        if os.path.exists(p):
            with open(p, encoding='utf-8') as fh:
                rows.append(json.load(fh))
    return rows


def ms(vals, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '—'
    if len(vals) == 1:
        return f'{vals[0]:.{nd}f}'
    return f'{np.mean(vals):.{nd}f} ± {np.std(vals):.{nd}f}'


def bold_min(cells):
    """[(값 목록, 소수 자릿수)] -> 문자열 목록, 평균이 가장 작은 칸만 굵게 (값 없는 칸은 '—')"""
    means = [np.mean([v for v in c if v is not None]) if any(v is not None for v in c) else np.inf for c in cells]
    best = int(np.argmin(means))
    return [f'**{ms(c)}**' if i == best and np.isfinite(means[i]) else ms(c) for i, c in enumerate(cells)]


def knn(name):
    p = os.path.join(KNN, f'summary_{name}.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as fh:
        return json.load(fh)


def ensemble(name):
    """seed 앙상블 MPJPE (uncertainty.py --mc 0 --max-test 큰 값 --name <이름>_full, test 전체)"""
    p = os.path.join(UNC, f'{name}_full.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as fh:
        return json.load(fh)['methods'].get('ensemble', {}).get('mpjpe', {}).get('mean')


def dtpose(name, root):
    """DT-Pose 재현 예측 -> MPJPE / PA / root 위치 오차 (mm). 파일이 없으면 None"""
    p = os.path.join(DTP, f'{name}.npz')
    if not os.path.exists(p):
        return None
    d = np.load(p)
    pred, gt = d['pred'].astype(np.float64) * 1000, d['gt'].astype(np.float64) * 1000
    a, b = pred - pred.mean(1, keepdims=True), gt - gt.mean(1, keepdims=True)
    U, S, Vt = np.linalg.svd(np.einsum('nki,nkj->nij', a, b))
    sgn = np.sign(np.linalg.det(U @ Vt))
    U[:, :, -1] *= sgn[:, None]
    S[:, -1] *= sgn
    R = U @ Vt
    scale = S.sum(1) / (a ** 2).sum((1, 2))
    aligned = scale[:, None, None] * a @ R + gt.mean(1, keepdims=True)
    rel = (pred - pred[:, root:root + 1]) - (gt - gt[:, root:root + 1])
    return {'mpjpe': float(np.linalg.norm(pred - gt, axis=-1).mean()),
            'pa': float(np.linalg.norm(aligned - gt, axis=-1).mean()),
            'root': float(np.linalg.norm(pred[:, root] - gt[:, root], axis=-1).mean()),
            'rr': float(np.linalg.norm(rel, axis=-1).mean())}


OURS = {('P1', 'S1'): ('sslhardcalx', 'test'), ('P1', 'S2'): ('sslhardcal', 'test'),
        ('P1', 'S3'): ('sslhardcal', 'test'), ('P3', 'S3'): ('sslhardcal', 'test')}


def table_mmfi():
    from wifihpe.data import mmfi
    lines = ['## 표 1. MM-Fi (1:1, mm, 보정셋 선택 · seed 3)', '',
             '| | 우리 MPJPE | 우리 앙상블 | PA | root 위치 | 골반 기준 | 직접 회귀 (코드북 1) | 회귀 앙상블 | kNN (보정셋 k) | 평균 자세 | DT-Pose 재현 | n |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for proto in ('P1', 'P2', 'P3'):
        s = knn('mmfi' if proto == 'P1' else f'mmfi_{proto}') or {}
        for split in ('S1', 'S2', 'S3'):
            tag, test = OURS.get((proto, split), ('sslhardcal', 'test'))
            r = load(f'mmfi_{proto}_{split}_c100_*_{tag}_s*', test)
            rtag = 'regcalx' if (proto, split) == ('P1', 'S1') else 'regcal' 
            g = load(f'mmfi_{proto}_{split}_c1_*_{rtag}_s*', 'test')
            b = s.get(split, {})
            dt = dtpose(DTP_FILES[(proto, split)], mmfi.ROOT_JOINT)
            # 굵게 = 단일 모델 1:1 MPJPE 중 최소 (우리 / 직접 회귀 / kNN / 평균 자세 / DT-Pose; 앙상블 제외)
            o, rg, kn, cn, d = bold_min([[x['full_mpjpe'] for x in r], [x['full_mpjpe'] for x in g],
                                         [b.get('knn_sel', {}).get('mpjpe')], [b.get('const', {}).get('mpjpe')],
                                         [dt and dt['mpjpe']]])
            lines.append(
                f"| {proto}-{split} | {o} | {ms([ensemble(f'mmfi_{proto}_{split}')])} "
                f"| {ms([x['full_pa_mpjpe'] for x in r])} "
                f"| {ms([x['full_root_err'] for x in r])} | {ms([x['full_rr_mpjpe'] for x in r])} "
                f"| {rg} | {ms([ensemble(f'mmfi_{proto}_{split}_reg')])} "
                f"| {kn} | {cn} | {d} | {len(r)} |")
    lines += ['', "P2/P3 의 DT-Pose S2/S3 는 P3 train 피험자로 한 사전학습을 같이 쓴다."
              " 굵게 = 단일 모델 MPJPE 최소 (앙상블 제외)."]
    au = {sp: dtpose(f'dtpose_p2_{sp.lower()}a', mmfi.ROOT_JOINT) for sp in ('S2', 'S3')}   # 저자 설정 재실행
    if all(au.values()):
        lines.append('DT-Pose 저자 설정 (P2 사전학습을 P2 train 13 동작으로, 1 회): '
                     + ', '.join(f"P2-{sp} {v['mpjpe']:.1f} (root {v['root']:.1f}, 골반 기준 {v['rr']:.1f}, PA {v['pa']:.1f})"
                                 for sp, v in au.items()) + ' — 본표의 공유 사전학습 판 (우리 사전학습과 같은 27 동작) 이 DT-Pose 에 더 유리하다.')
    return lines


def table_mmfi_decomp():
    """표 1b: 모든 방법을 같은 4 지표로 (규칙: MPJPE 를 root 위치 / 골반 기준 / PA 로 분해)"""
    from wifihpe.data import mmfi
    lines = ['## 표 1b. MM-Fi 지표 분해 (1:1, mm) — 모든 방법 같은 4 지표', '',
             '| | 방법 | MPJPE | root 위치 | 골반 기준 | PA |', '|---|---|---|---|---|---|']
    for proto in ('P1', 'P2', 'P3'):
        s = knn('mmfi' if proto == 'P1' else f'mmfi_{proto}') or {}
        for split in ('S1', 'S2', 'S3'):
            tag, test = OURS.get((proto, split), ('sslhardcal', 'test'))
            r = load(f'mmfi_{proto}_{split}_c100_*_{tag}_s*', test)
            b = s.get(split, {})
            dt = dtpose(DTP_FILES[(proto, split)], mmfi.ROOT_JOINT) or {}
            rows = [('우리 (seed %d)' % len(r), [[x[k] for x in r] for k in ('full_mpjpe', 'full_root_err', 'full_rr_mpjpe', 'full_pa_mpjpe')]),
                    (f"kNN (k={b.get('k_sel')})", [[b.get('knn_sel', {}).get(k)] for k in ('mpjpe', 'root', 'rr', 'pa')]),
                    ('평균 자세', [[b.get('const', {}).get(k)] for k in ('mpjpe', 'root', 'rr', 'pa')]),
                    ('DT-Pose 재현', [[dt.get(k)] for k in ('mpjpe', 'root', 'rr', 'pa')])]
            cols = [bold_min([v[j] for _, v in rows]) for j in range(4)]       # 지표마다 최소를 굵게
            for i, (name, v) in enumerate(rows):
                lines.append(f"| {proto + '-' + split if i == 0 else ''} | {name} | " + ' | '.join(c[i] for c in cols) + ' |')
    lines += ['', '골반 기준 = 골반을 맞춘 뒤 MPJPE (자세 모양), root 위치 = 골반 관절 위치 오차. kNN·평균 자세 PA 는 test 3 프레임마다 1 개로 잼 (knn.py). kNN 의 k 는 보정셋 MPJPE 로 {1,5,10,20,50,100,200} 중 고름 (방법 이름에 표시).']
    return lines


def table_piw3d():
    from wifihpe.data import piw3d
    s = (knn('piw3d') or {}).get('1', {})
    dt = dtpose('dtpose_piw3d_p1', piw3d.ROOT_JOINT) or {}
    r = load('piw3d_official_p1_f9_c100_*_e600cal_s*', 'test')
    g = load('piw3d_official_p1_f9_c1_*_regcal_s*', 'test')
    gl = load('piw3d_official_p1_f9_c1_*_regcal_lr3e-4_s*', 'test')   
    top = lambda k: [x['piw3d_official_topk'][k] for x in r if x.get('piw3d_official_topk')]
    lines = ['## 표 2. Person-in-WiFi 3D 1인, 공식 분할 (같은 녹화의 시간 구간)', '',
             '| | 1:1 | PA | root | best-of-5 | best-of-100 (공식) |', '|---|---|---|---|---|---|',
             f"| 우리 (9프레임 600 epoch, seed {len(r)}) | **{ms([x['full_mpjpe'] for x in r])}** "
             f"| {ms([x['full_pa_mpjpe'] for x in r])} | {ms([x['full_root_err'] for x in r])} "
             f"| {ms(top('5'))} | {ms(top('100'))} |",
             f"| 우리 앙상블 (seed {len(r)} 평균) | **{ms([ensemble('piw3d_official_f9')])}** | — | — | — | — |",
             f"| 직접 회귀 (코드북 1, seed {len(g)}) | {ms([x['full_mpjpe'] for x in g])} | {ms([x['full_pa_mpjpe'] for x in g])} "
             f"| {ms([x['full_root_err'] for x in g])} | — | — |",
             f"| 직접 회귀 앙상블 | {ms([ensemble('piw3d_official_f9_reg')])} | — | — | — | — |",
             f"| 직접 회귀, lr 3e-4 (보정셋으로 고름, seed {len(gl)}) | {ms([x['full_mpjpe'] for x in gl])} "
             f"| {ms([x['full_pa_mpjpe'] for x in gl])} | {ms([x['full_root_err'] for x in gl])} | — | — |",
             f"| DT-Pose 재현 (공개 코드, 마지막 epoch, 1 회) | {ms([dt.get('mpjpe')])} | {ms([dt.get('pa')])} "
             f"| {ms([dt.get('root')])} | — | — |",
             f"| kNN (학습 없음) | {ms([s.get('knn_sel', {}).get('mpjpe')])} (k={s.get('k_sel')}) | {ms([s.get('knn_sel', {}).get('pa')])} "
             f"| {ms([s.get('knn_sel', {}).get('root')])} | {ms([s.get('official_nb5')])} | {ms([s.get('official_nb100')])} |",
             f"| train 무작위 100명 (CSI 안 봄) | — | — | — | — | {REF['piw3d_random100']['official']} |"]
    lines.append('| 문헌 (공식 규약, 전체 모델의 1인 부분) | — | — | — | — | '
                 + ' / '.join(f'{k} {v}' for k, v in REF['piw3d_lit'].items()) + ' |')
    return lines


def table_xenv():
    lines = ['## 표 3. Person-in-WiFi 3D 새 환경 (1인, 1프레임 100 epoch, seed 1)', '',
             '| | 우리 1:1 | 우리 골반 기준 | 우리 공식 100 | kNN 1:1 (보정셋 k) | kNN 공식 100 | 평균 자세 1:1 | 무작위 100 공식 |',
             '|---|---|---|---|---|---|---|---|']
    ks = []
    for x in ('xenv1', 'xenv2', 'xenv5'):
        r = load(f'piw3d_{x}_p1_c100_*_ampcal_s0', 'test')
        s = (knn(f'piw3d_{x}') or {}).get('1', {})
        ks.append(f"{x} k={s.get('k_sel')}")
        lines.append(
            f"| {x} | {ms([v['full_mpjpe'] for v in r], 0)} | {ms([v['full_rr_mpjpe'] for v in r], 0)} "
            f"| {ms([v['piw3d_official_topk']['100'] for v in r if v.get('piw3d_official_topk')], 0)} "
            f"| {ms([s.get('knn_sel', {}).get('mpjpe')], 0)} | {ms([s.get('official_nb100')], 0)} "
            f"| {REF['piw3d_const'][x]} | {REF['piw3d_random100'][x]} |")
    lines += ['', 'kNN 1:1 의 k 는 보정셋 MPJPE 로 {1,5,10,20,50,100,200} 중 고름: ' + ', '.join(ks)]
    return lines


def table_lc():
    s = (knn('piw3d') or {}).get('1', {})
    lines = ['## 표 4. 학습 곡선 (PiW3D 1인 공식, 우리 1프레임 100 epoch seed 0)', '',
             '| train 비율 | 우리 1:1 | 우리 공식 100 |', '|---|---|---|']
    for f in ('0.1', '0.25', '0.5', '1.0'):
        r = load(f'piw3d_official_p1_c100_*_lc{f}_s0', 'test')
        lines.append(f"| {float(f) * 100:g}% | {ms([v['full_mpjpe'] for v in r])} "
                     f"| {ms([v['piw3d_official_topk']['100'] for v in r if v.get('piw3d_official_topk')])} |")
    lines += ['', f"kNN 100%: 1:1 {ms([s.get('knn_sel', {}).get('mpjpe')])} / 공식 100 {ms([s.get('official_nb100')])}"
              " (1·5·10·25·50% 는 knn_baseline README)"]
    return lines


METHOD_NAMES = {'ours': '우리 분포 (단일)', 'mc_dropout': 'MC dropout N=20', 'ensemble': '앙상블 (seed 3)',
                'ensemble+dist': '앙상블 + 분포'}


def table_unc():
    lines = ['## 표 5. 불확실성 (test 솎음, mm. ρ·AURG 높을수록, AUSE·ECE 낮을수록 좋다)', '']
    for p in sorted(glob(os.path.join(UNC, '*.json'))):
        if p.endswith('_full.json'):         # 앙상블 정확도용 (test 전체, MC 없음) - 표 1·2 에 쓴다
            continue
        with open(p, encoding='utf-8') as fh:
            r = json.load(fh)
        lines += [f"### {r['dataset']}{' — 직접 회귀 (코드북 1)' if p.endswith('_reg.json') else ''} (test {r['n_test']} / 보정 {r['n_calib']}, T={r['temps']})", '',
                  '| 방법 | MPJPE | Spearman ρ | AUSE | AURG | ECE (mm) | MPJPE@50% | MPJPE@80% |',
                  '|---|---|---|---|---|---|---|---|']
        for m, v in r['methods'].items():
            if p.endswith('_reg.json') and m in ('ours', 'ensemble+dist'):
                continue                     # 직접 회귀는 분포가 없다 (u = 0)
            f = lambda k, nd=1: (f"{v[k]['mean']:.{nd}f}" + (f" ± {v[k]['std']:.{nd}f}" if v[k]['n'] > 1 else ''))
            lines.append(f"| {METHOD_NAMES.get(m, m)} | {f('mpjpe')} | {f('spearman', 3)} | {f('ause')} | {f('aurg')} "
                         f"| {f('ece_mm')} | {f('mpjpe@50')} | {f('mpjpe@80')} |")
        lines.append('')
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=None, help='markdown 로 저장할 경로')
    args = ap.parse_args()

    lines = ['# 본표 (scripts.make_tables 자동 생성)', '']
    for t in (table_mmfi, table_mmfi_decomp, table_piw3d, table_xenv, table_lc, table_unc):
        lines += t() + ['']
    text = '\n'.join(lines)
    print(text)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as fh:
            fh.write(text)


if __name__ == '__main__':
    main()
