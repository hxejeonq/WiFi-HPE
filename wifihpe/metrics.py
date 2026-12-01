"""Pose metrics (numpy).

A pose array has C channels per joint: (x, y, z, conf) with C = 4 and dims = 3.

    compute_mpjpe      mean joint error over the measured joints
    compute_pa_mpjpe   MPJPE after Procrustes alignment (scale + rotation + translation)

Joints that were not measured ((0, 0, 0) or confidence below KP_VALID_CONF_THRESH) are left out.
"""

import numpy as np

from wifihpe import config as cfg


# =====================================================================
# 좌표 뷰 / 결측 마스크
# =====================================================================
# 관절당 채널 수의 상한. (x,y,conf) 3 또는 (x,y,z,conf) 4 까지만 있다.
# (N, K*C) 평탄형과 (..., K, C) 형을 구분하는 데 쓴다 - 마지막 축이 이보다 크면
# 평탄형으로 본다 (N 이 우연히 K 와 같아도 헷갈리지 않는다).
_MAX_CHANNELS = 4


def _pose_view(pose, dims=3, num_keypoints=None):
    """포즈 배열 -> (N, K, C) float64 뷰.

    받는 형태: (K*C,) / (N, K*C) / (K, C) / (N, K, C)
    """

    if num_keypoints is None:
        raise ValueError('num_keypoints 가 필요하다')
    k = num_keypoints

    arr = np.asarray(pose, dtype=np.float64)

    if arr.ndim == 0:
        raise ValueError("포즈가 스칼라다")

    if arr.ndim >= 2 and arr.shape[-2] == k and arr.shape[-1] <= _MAX_CHANNELS:
        c = arr.shape[-1]
    else:
        c, rem = divmod(arr.shape[-1], k)

        if rem or c == 0:
            raise ValueError(
                f"포즈 크기 {arr.shape} 를 관절 {k}개로 나눌 수 없다 "
                f"(num_keypoints 가 맞는지 확인)"
            )

    if c < dims:
        raise ValueError(f"dims={dims} 인데 좌표 채널이 {c}개뿐이다")

    return arr.reshape(-1, k, c)


def _split_coords(view, dims):
    """(N, K, C) -> (좌표 (N, K, dims), confidence (N, K) 또는 None)"""

    coords = view[..., :dims]
    conf = view[..., dims] if view.shape[-1] > dims else None

    return coords, conf


def joint_valid_mask(pose, dims=3, num_keypoints=None):
    """실제로 관측된 관절만 True 인 (N, K) 마스크.

    미측정 관절은 (0,0,0) 으로 들어온다. confidence 채널이 있으면 그것도 본다.
    confidence 가 아예 없는 포맷(MM-Fi GT 는 xyz 뿐)은 원점 여부만으로 판정한다.

    배치와 3D 를 받는다.
    """

    view = _pose_view(pose, dims=dims, num_keypoints=num_keypoints)

    coords, conf = _split_coords(view, dims)

    ok = np.linalg.norm(coords, axis=-1) > cfg.KP_EPS

    if conf is not None:
        ok &= conf > cfg.KP_VALID_CONF_THRESH

    return ok


# ---------------------------------------------------------------------
# 아래 지표들은 GT 의 미검출 관절을 기본으로 제외한다. 전 관절로 재려면 mask=False 를 넘긴다.
# ---------------------------------------------------------------------


def _resolve_mask(gt_pose, mask, dims=3, num_keypoints=None):
    """-> None (마스킹 안 함) 또는 (K,) / (N, K) bool"""

    if mask is False:
        return None

    if mask is None:
        m = joint_valid_mask(gt_pose, dims=dims, num_keypoints=num_keypoints)
        # 단일 포즈는 (K,) 로 돌려준다
        return m[0] if m.shape[0] == 1 else m

    return np.asarray(mask, dtype=bool)


def _select(error, mask):
    """error (N, K) 에서 마스크에 걸린 값만 1차원으로 뽑는다."""

    if mask is None:
        return error.reshape(-1)

    m = np.asarray(mask, dtype=bool)

    if m.ndim == 1:
        m = np.broadcast_to(m, error.shape)

    return error[m]


def _joint_error(gt_pose, pred_pose, dims=3, num_keypoints=None):
    """관절별 유클리드 오차 (N, K)."""

    gt = _pose_view(gt_pose, dims=dims, num_keypoints=num_keypoints)[..., :dims]
    pred = _pose_view(pred_pose, dims=dims, num_keypoints=num_keypoints)[..., :dims]

    return np.linalg.norm(gt - pred, axis=-1)


def compute_mpjpe(gt_pose, pred_pose, mask=None, dims=3, num_keypoints=None):
    """관절당 평균 오차. 마스크에 걸린 관절만 pooling 한다."""

    error = _joint_error(gt_pose, pred_pose, dims=dims, num_keypoints=num_keypoints)

    m = _resolve_mask(gt_pose, mask, dims=dims, num_keypoints=num_keypoints)

    kept = _select(error, m)

    if kept.size == 0:
        return float('nan')

    return float(np.mean(kept))


# =====================================================================
# PA-MPJPE (Procrustes 정렬 후 MPJPE)
# =====================================================================
# 위치/방향/크기를 맞춘 뒤 남는 오차 (형태 오차). 정렬은 Umeyama(1991) 의 닫힌 해다: Y ~= s R X + t 를 최소제곱으로 푼다.


def _umeyama(X, Y, with_scale=True, allow_reflection=False):
    """Y ~= s R X + t 를 푸는 닫힌 해. -> (s, R (d,d), t (d,))

    X, Y: (n, d) 대응점. n >= d 여야 회전이 결정된다.
    """

    n, d = X.shape

    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)

    Xc = X - mu_x
    Yc = Y - mu_y

    var_x = float((Xc ** 2).sum()) / n

    cov = (Yc.T @ Xc) / n

    U, D, Vt = np.linalg.svd(cov)

    S = np.ones(d)

    # 반사(거울상)는 회전이 아니다. det < 0 이면 가장 작은 특이값 축을 뒤집어 막는다.
    # 왼팔/오른팔이 뒤바뀐 예측이 "정렬만 하면 완벽"으로 보이는 걸 방지한다.
    if not allow_reflection and np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1] = -1.0

    R = U @ np.diag(S) @ Vt

    if with_scale and var_x > 1e-12:
        s = float((D * S).sum() / var_x)
    else:
        s = 1.0

    t = mu_y - s * (R @ mu_x)

    return s, R, t


def procrustes_align(pred, gt, mask=None, with_scale=True, allow_reflection=False):
    """pred (K, d) 를 gt (K, d) 에 맞춘 사본. 정렬은 mask 가 True 인 관절로만 fit 한다.

    변환 자체는 전 관절에 적용한다 (마스크는 "무엇으로 맞출지"이지
    "무엇을 옮길지"가 아니다).

    정렬을 결정할 수 없으면 (유효 관절 < d+1, 또는 점들이 한 점으로 뭉침) None.
    """

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)

    d = pred.shape[-1]

    if mask is None:
        sel = slice(None)
        n = len(pred)
    else:
        mask = np.asarray(mask, dtype=bool)
        sel = mask
        n = int(mask.sum())

    # d+1 점 미만이면 회전이 유일하게 정해지지 않는다.
    # (d 점은 무조건 완벽히 겹칠 수 있어서 PA-MPJPE 가 0 으로 나온다 - 의미 없는 0)
    if n < d + 1:
        return None

    X = pred[sel]
    Y = gt[sel]

    if float(((X - X.mean(axis=0)) ** 2).sum()) < 1e-12:
        return None

    s, R, t = _umeyama(X, Y, with_scale=with_scale, allow_reflection=allow_reflection)

    return s * (pred @ R.T) + t


def compute_pa_mpjpe(gt_pose, pred_pose, mask=None, dims=3, num_keypoints=None,
                     with_scale=True, allow_reflection=False, reduce='mean'):
    """Procrustes(scale + 회전 + 평행이동) 정렬 후 MPJPE.

    포즈 하나씩 정렬한 뒤 그 포즈의 MPJPE 를 내고, 마지막에 포즈 평균을 낸다
    (정렬이 포즈마다 다르므로 관절을 통째로 pooling 하면 안 된다.
    compute_mpjpe 의 pooling 과 다른 점이 여기다).

    정렬 불가 포즈(유효 관절 < dims+1)는 NaN 이고 평균에서 빠진다.
    전부 불가면 NaN.

    reduce=None 이면 포즈별 (N,) 배열을 그대로 돌려준다.
    """

    gt = _pose_view(gt_pose, dims=dims, num_keypoints=num_keypoints)[..., :dims]
    pred = _pose_view(pred_pose, dims=dims, num_keypoints=num_keypoints)[..., :dims]

    m = _resolve_mask(gt_pose, mask, dims=dims, num_keypoints=num_keypoints)

    if m is not None:
        m = np.asarray(m, dtype=bool)
        if m.ndim == 1:
            m = np.broadcast_to(m, gt.shape[:2])

    out = np.full(len(gt), np.nan)

    for i in range(len(gt)):

        mi = None if m is None else m[i]

        aligned = procrustes_align(
            pred[i], gt[i],
            mask=mi,
            with_scale=with_scale,
            allow_reflection=allow_reflection,
        )

        if aligned is None:
            continue

        error = np.linalg.norm(aligned - gt[i], axis=-1)

        if mi is not None:
            error = error[mi]

        if error.size:
            out[i] = error.mean()

    if reduce is None:
        return out

    if np.all(np.isnan(out)):
        return float('nan')

    return float(np.nanmean(out))
