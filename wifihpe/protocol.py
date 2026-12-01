"""평가 방식 R1 (논문 5절): 정답 사람 하나에 예측 하나, 존재 확률 임계값 + Hungarian 매칭.

같은 예측 파일에서 공식 규약(greedy, 남는 예측 무벌점)과 1:1 점수를 함께 낸다.

    python -m scripts.evaluate_protocol --pred runs/x/pred_test.npz --calib runs/x/pred_calib.npz

R1 의 1:1 점수
--------------
1. 존재 확률 score >= thr 인 예측만 남긴다. thr 는 보정셋에서 고른다 (R4, `select_threshold`).
2. GT 사람 x 남은 예측의 평균 관절거리 행렬에서 Hungarian(최소 합) 으로 1:1 배정.
3. 배정된 GT 의 MPJPE / PA-MPJPE 를 평균한다. 놓친 사람(miss)과 짝 없는 예측(FP)은
   따로 센다 -> 예측을 더 내는 것이 공짜가 아니다.

공식 규약 (`official`) 은 piw3d.official_mpjpe 와 같은 greedy 배정이고 score 를 보지 않는다.
다른 점 하나: 여기서는 GT 의 결측 관절(NaN)을 빼고 잰다 (공식 코드는 마스크가 없다.
Person-in-WiFi 3D GT 는 결측이 없어 값이 같다).

예측 파일 형식 (npz, pickle 없음). 사람 단위로 평평하게 펴고 프레임 번호로 묶는다:
    gt        (Ng, J, 3)  GT 사람. 결측 관절은 NaN
    gt_frame  (Ng,)       그 사람의 프레임 번호
    pred      (Np, J, 3)  예측 사람
    pred_frame(Np,)
    score     (Np,)       존재 확률. 없으면 전부 1 (존재 head 가 없는 모델 = 임계값 무의미)
    n_frames  ()          프레임 수 (GT 도 예측도 없는 프레임까지 센다)
"""

import argparse
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from wifihpe import metrics

DEFAULT_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


# ---------------------------------------------------------------------------
# 프레임 하나
# ---------------------------------------------------------------------------

def _dist_matrix(real, pred):
    """(n, J, 3), (m, J, 3) -> (n, m) 평균 관절거리. GT 결측 관절(NaN)은 뺀다."""
    d = np.linalg.norm(real[:, None] - pred[None], axis=-1)                     # (n, m, J)
    with np.errstate(invalid='ignore'):
        return np.nanmean(d, axis=-1) if d.size else np.zeros((len(real), len(pred)))


def match_one_to_one(real, pred, score=None, thr=0.0):
    """R1 매칭. -> dict(gt_err (n,) NaN=놓침, assign (n,) -1=놓침, n_miss, n_fp, keep (m,) bool)

    real (n, J, 3) GT 사람들, pred (m, J, 3) 예측들, score (m,) 존재 확률.
    """
    real = np.asarray(real, np.float64)
    pred = np.asarray(pred, np.float64)
    score = np.ones(len(pred)) if score is None else np.asarray(score, np.float64)

    keep = score >= thr
    idx = np.flatnonzero(keep)
    n = len(real)

    gt_err = np.full(n, np.nan)
    assign = -np.ones(n, int)

    if n and len(idx):
        d = _dist_matrix(real, pred[idx])
        rows, cols = linear_sum_assignment(np.nan_to_num(d, nan=1e12))   # 관절이 전부 결측인 GT 방어
        gt_err[rows] = d[rows, cols]
        assign[rows] = idx[cols]

    n_match = int((assign >= 0).sum())

    return {
        'gt_err': gt_err,
        'assign': assign,
        'n_miss': n - n_match,
        'n_fp': int(len(idx) - n_match),
        'keep': keep,
    }


def official_greedy(real, pred):
    """공식 규약: 가장 가까운 쌍부터 greedy 1:1, 남는 예측 무벌점, score 무시. -> (n,) GT 별 오차.

    예측이 GT 보다 적으면 배정 못 받은 GT 는 마지막 예측으로 잰다 (원 코드 동작).
    """
    real = np.asarray(real, np.float64)
    pred = np.asarray(pred, np.float64)
    d = _dist_matrix(real, pred)
    corres = -np.ones(len(real), int)
    used = np.zeros(len(pred), bool)

    for flat in np.argsort(d, axis=None, kind='stable'):
        i, j = divmod(int(flat), d.shape[1])
        if corres[i] < 0 and not used[j]:
            corres[i], used[j] = j, True

    corres[corres < 0] = len(pred) - 1
    return d[np.arange(len(real)), corres]


# ---------------------------------------------------------------------------
# 예측 파일
# ---------------------------------------------------------------------------

def save_pred(path, gt, gt_frame, pred, pred_frame, score=None, n_frames=None):
    gt_frame = np.asarray(gt_frame, np.int64)
    pred_frame = np.asarray(pred_frame, np.int64)
    if n_frames is None:
        n_frames = int(max(gt_frame.max(initial=-1), pred_frame.max(initial=-1)) + 1)
    np.savez_compressed(
        path,
        gt=np.asarray(gt, np.float32), gt_frame=gt_frame,
        pred=np.asarray(pred, np.float32), pred_frame=pred_frame,
        score=np.ones(len(pred_frame), np.float32) if score is None else np.asarray(score, np.float32),
        n_frames=np.int64(n_frames),
    )


def load_frames(path):
    """예측 파일 -> [(real (n,J,3), pred (m,J,3), score (m,)), ...] 프레임 순서대로."""
    z = np.load(path, allow_pickle=False)
    gt, gf = z['gt'].astype(np.float64), z['gt_frame']
    pr, pf = z['pred'].astype(np.float64), z['pred_frame']
    sc = z['score'].astype(np.float64) if 'score' in z.files else np.ones(len(pf))
    n_frames = int(z['n_frames']) if 'n_frames' in z.files else int(max(gf.max(initial=-1), pf.max(initial=-1)) + 1)

    frames = []
    for f in range(n_frames):
        gi, pi = gf == f, pf == f
        frames.append((gt[gi], pr[pi], sc[pi]))
    return frames


# ---------------------------------------------------------------------------
# 집계
# ---------------------------------------------------------------------------

def evaluate(frames, thr=0.0, with_pa=True):
    """R1 1:1 점수 + 공식 점수. frames = load_frames(...) 결과."""
    err, pa, n_gt, n_miss, n_fp, n_pred_kept = [], [], 0, 0, 0, 0
    off = []

    for real, pred, score in frames:
        n_gt += len(real)
        if len(real) and len(pred):
            off.extend(official_greedy(real, pred))

        m = match_one_to_one(real, pred, score, thr)
        n_miss += m['n_miss']
        n_fp += m['n_fp']
        n_pred_kept += int(m['keep'].sum())

        for i in np.flatnonzero(m['assign'] >= 0):
            err.append(m['gt_err'][i])
            if with_pa:
                g = real[i]
                pa.append(metrics.compute_pa_mpjpe(
                    np.nan_to_num(g), pred[m['assign'][i]], mask=~np.isnan(g).any(-1),
                    dims=3, num_keypoints=g.shape[0]))

    n_frames = len(frames)
    return {
        'threshold': float(thr),
        'mpjpe': float(np.mean(err)) if err else None,           # 배정된 사람만
        'pa_mpjpe': float(np.nanmean(pa)) if pa else None,
        'n_gt': n_gt,
        'n_matched': n_gt - n_miss,
        'miss_rate': n_miss / n_gt if n_gt else None,
        'fp_per_frame': n_fp / n_frames if n_frames else None,
        'n_fp': n_fp,
        'n_pred_kept': n_pred_kept,
        'official': float(np.mean(off)) if off else None,          # greedy, 남는 예측 무벌점
    }


def select_threshold(frames, grid=DEFAULT_GRID):
    """보정셋에서 (놓친 사람 + 짝 없는 예측) / GT 사람 수 가 가장 작은 임계값. 같으면 MPJPE 가 낮은 쪽.

    -> (thr, {thr: (count_err, mpjpe)})
    """
    table = {}
    for t in grid:
        r = evaluate(frames, float(t), with_pa=False)
        count_err = (r['n_gt'] - r['n_matched'] + r['n_fp']) / max(r['n_gt'], 1)
        table[float(t)] = (count_err, r['mpjpe'] if r['mpjpe'] is not None else np.inf)
    best = min(table, key=lambda t: table[t])
    return best, table


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pred', required=True, help='test 예측 파일 (npz)')
    ap.add_argument('--calib', default=None, help='보정셋 예측 파일. 임계값을 여기서 고른다 (R4)')
    ap.add_argument('--thr', type=float, default=None, help='임계값을 직접 준다 (보정셋보다 우선)')
    ap.add_argument('--out', default=None, help='결과 JSON')
    args = ap.parse_args()

    test = load_frames(args.pred)

    if args.thr is not None:
        thr, src, table = args.thr, '--thr', None
    elif args.calib:
        thr, table = select_threshold(load_frames(args.calib))
        src = '보정셋 (놓침 + FP 최소)'
    else:
        thr, src, table = 0.0, '보정셋 없음 -> 0 (모든 예측 사용)', None

    r = evaluate(test, thr)
    r['threshold_source'] = src

    print(f"[R1] 존재 확률 임계값 {thr:g} ({src})")
    fmt = lambda v: '-' if v is None else f"{v:.2f}"
    print(f"  1:1 (Hungarian)  MPJPE {fmt(r['mpjpe'])}  PA {fmt(r['pa_mpjpe'])}  "
          f"(배정 {r['n_matched']}/{r['n_gt']})")
    print(f"  놓친 사람 {100 * (r['miss_rate'] or 0):.2f}%   짝 없는 예측 {r['fp_per_frame']:.3f} / 프레임")
    print(f"  공식 (greedy, 남는 예측 무벌점)  {fmt(r['official'])}")

    if args.out:
        if table is not None:
            r['threshold_table'] = {str(t): {'count_err': c, 'mpjpe': m if np.isfinite(m) else None}
                                    for t, (c, m) in table.items()}
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(r, fh, ensure_ascii=False, indent=2)
        print(f"[saved] {args.out}")


if __name__ == '__main__':
    main()
