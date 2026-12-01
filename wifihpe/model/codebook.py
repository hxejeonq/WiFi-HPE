"""Training poses -> codebook + labels (Sec. 6).

  1. Codebook: k-means that tolerates missing joints (k-POD, Chi et al. 2016). Missing joints are
     filled with the center of the assigned cluster and k-means is repeated. When no joint is
     missing (MM-Fi, single-person Person-in-WiFi 3D) this is a single k-means run.
  2. Label: the nearest codebook pose, measured on the measured joints only.
  3. n_valid: the number of measured joints of each pose (label weight).

The codebook is built on root-relative poses (root_relative()). The root joint is then exactly at
the origin, which would count as "not measured", so the valid mask is computed on the absolute
poses beforehand and passed as valid=.
"""

import numpy as np

from wifihpe import metrics


def build_candidates(
    poses,
    num_candidates=100,
    num_keypoints=None,
    dims=3,
    seed=0,
    min_valid=None,
    verbose=True,
    valid=None,
    kpod_iters=10,
    kpod_tol=1e-3,
):
    """-> dict(candidates, labels, n_valid, complete_ratio)

    poses  : (N, K, C) - C 는 dims 또는 dims+1 (confidence)
    valid  : (N, K) bool - 주면 poses 에서 유효 관절을 다시 판정하지 않는다 (root-relative 용)
    반환:
        candidates (num_candidates, K, dims) float32
        labels     (N,) int64   - 배정 못한 포즈는 -1
        n_valid    (N,) int32
    """

    from sklearn.cluster import KMeans

    from wifihpe import config as cfg

    poses = np.asarray(poses, dtype=np.float64)

    if poses.ndim != 3:
        raise ValueError(f"poses 는 (N, K, C) 여야 한다: {poses.shape}")

    k = poses.shape[1] if num_keypoints is None else int(num_keypoints)

    if poses.shape[1] != k:
        raise ValueError(f"관절 수 불일치: {poses.shape[1]} != {k}")

    min_valid = cfg.MIN_VALID_KP if min_valid is None else min_valid

    n = len(poses)

    valid = _resolve_valid(poses, valid, dims, k)                         # (N, K)
    n_valid = valid.sum(axis=1).astype(np.int32)

    complete = n_valid == k

    xy = poses[..., :dims]

    kpod_info = ''

    if complete.all():
        # 결측이 없으면 k-means 한 번이다
        if complete.sum() < num_candidates:
            raise ValueError(
                f"complete 포즈가 {int(complete.sum())}개뿐이라 candidate "
                f"{num_candidates}개를 뽑을 수 없다 (전체 {n}, 관절 {k})"
            )

        km = KMeans(n_clusters=num_candidates, random_state=seed, n_init=10)
        km.fit(xy[complete].reshape(int(complete.sum()), -1))

        centers = km.cluster_centers_.reshape(num_candidates, k, dims)

    else:
        # 한 번도 관측되지 않은 관절은 실제 데이터에선 있을 수 없다 - 유효 마스크가 틀린 것이다.
        # 대표 사례: root-relative 좌표를 valid= 없이 넘기면 root 가 전부 원점 = 미검출이 된다.
        never = np.flatnonzero(~valid.any(axis=0))

        if len(never):
            raise ValueError(
                f"관절 {never.tolist()} 이 한 번도 관측되지 않았다 - 유효 마스크를 확인할 것 "
                f"(root-relative 좌표면 절대 좌표에서 구한 마스크를 valid= 로 넘긴다)"
            )

        # 군집에는 최소 유효 관절 수를 넘는 포즈만 쓴다 (라벨 배정 규칙과 같다)
        use = n_valid >= min_valid

        if use.sum() < num_candidates:
            raise ValueError(
                f"유효 관절 {min_valid}개 이상인 포즈가 {int(use.sum())}개뿐이라 candidate "
                f"{num_candidates}개를 뽑을 수 없다 (전체 {n}, 관절 {k})"
            )

        centers, n_iter, changed = _kpod(
            xy[use], valid[use], num_candidates, seed, kpod_iters, kpod_tol
        )

        kpod_info = f", k-POD {n_iter}회 (마지막 배정 변화 {100 * changed:.2f}%)"

    candidates = centers.astype(np.float32)

    # ---------------- 라벨 ----------------
    assigned = assign_labels(
        poses, candidates, dims=dims, num_keypoints=k, min_valid=min_valid,
        valid=valid,
    )

    labels, dists = assigned['labels'], assigned['dists']

    dropped = int((labels < 0).sum())

    if verbose:
        ok = ~np.isnan(dists)
        print(
            f"[candidates] {num_candidates}개 (k-POD{kpod_info}, seed={seed}, dims={dims}, K={k})\n"
            f"  complete {complete.sum()}/{n} ({100 * complete.mean():.1f}%)\n"
            f"  라벨 배정 {n - dropped}/{n}"
            + (f" (유효 관절 < {min_valid} 라 버린 것 {dropped})" if dropped else "")
            + f"\n  최근접 거리 mean {np.nanmean(dists[ok]):.3f} / "
            f"p90 {np.nanpercentile(dists[ok], 90):.3f} / max {np.nanmax(dists[ok]):.3f}"
        )

    return {
        'candidates': candidates,
        'labels': labels,
        'n_valid': n_valid,
        'complete_ratio': float(complete.mean()),
    }


def assign_labels(poses, candidates, dims=3, num_keypoints=None, min_valid=None,
                  valid=None):
    """이미 있는 candidate 에 포즈를 배정한다. -> dict(labels, n_valid, dists)

    poses      (N, K, C)          C 는 dims 또는 dims+1(confidence)
    candidates (Nc, K, dims)      build_candidates 가 만든 것

    build_candidates 안에서도 이 함수를 쓰고, scripts.train 이 검증 셋에 train 의 codebook 을
    붙일 때도 쓴다 (라벨이 없으면 모델이 사람 없는 슬롯으로 보고 검증 지표를 건너뛴다).

    이 배정은 val 의 GT 를 본다. codebook 자체는 train 에서만 만들어지므로
    학습으로 새는 정보는 없다 (val GT 는 어차피 MPJPE 에 쓴다). codebook 을
    val 포즈로 다시 만드는 것과 혼동하지 말 것 - 그건 누수다.
    """

    from wifihpe import config as cfg

    poses = np.asarray(poses, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)

    k = poses.shape[1] if num_keypoints is None else int(num_keypoints)

    if candidates.shape[1:] != (k, dims):
        raise ValueError(
            f"candidate 모양이 안 맞는다: {candidates.shape} "
            f"(기대 (Nc, {k}, {dims}))"
        )

    min_valid = cfg.MIN_VALID_KP if min_valid is None else min_valid

    n = len(poses)

    valid = _resolve_valid(poses, valid, dims, k)
    n_valid = valid.sum(axis=1).astype(np.int32)

    complete = n_valid == k

    xy = poses[..., :dims]

    labels = np.full(n, -1, dtype=np.int64)
    dists = np.full(n, np.nan)

    # complete 포즈는 마스킹이 필요 없으므로 한 번에 계산한다 (N x C 거리행렬)
    if complete.any():
        flat = xy[complete].reshape(int(complete.sum()), 1, k, dims)
        d = np.linalg.norm(flat - candidates[None], axis=-1).mean(axis=-1)   # (n_c, C)

        idx = d.argmin(axis=1)
        labels[complete] = idx
        dists[complete] = d[np.arange(len(idx)), idx]

    # partial 은 유효 관절만으로 재야 한다 -> 한 개씩
    partial = (~complete) & (n_valid >= min_valid)

    for i in np.flatnonzero(partial):
        m = valid[i]
        d = np.linalg.norm(xy[i][m] - candidates[:, m, :], axis=-1).mean(axis=1)
        labels[i] = int(np.argmin(d))
        dists[i] = float(d[labels[i]])

    return {'labels': labels, 'n_valid': n_valid, 'dists': dists}


def _masked_nearest(xy, valid, centers, chunk=4096):
    """보이는 관절만으로 잰 관절 평균 거리의 최근접 중심. -> (idx (N,), dist (N,))"""

    idx = np.empty(len(xy), dtype=np.int64)
    dist = np.empty(len(xy))

    for s in range(0, len(xy), chunk):
        x = xy[s:s + chunk]
        v = valid[s:s + chunk].astype(np.float64)

        d = np.linalg.norm(x[:, None] - centers[None], axis=-1)             # (n, Nc, K)
        d = (d * v[:, None]).sum(-1) / v.sum(-1, keepdims=True).clip(min=1.0)

        idx[s:s + chunk] = d.argmin(1)
        dist[s:s + chunk] = d[np.arange(len(d)), idx[s:s + chunk]]

    return idx, dist


def _kpod(xy, valid, num_candidates, seed, iters, tol):
    """결측 허용 k-means. -> (centers (Nc, K, dims), 반복 수, 마지막 배정 변화 비율)

    초기화: 결측을 관절별 전체 평균으로 채우고 KMeans (n_init=10).
    반복:   배정은 보이는 관절만으로 재고, 결측은 배정된 중심값으로 채운 뒤
            그 중심에서 출발해 KMeans 를 다시 맞춘다. 배정 변화가 tol 아래면 멈춘다.
    """

    from sklearn.cluster import KMeans

    n, k, d = xy.shape

    mean = np.stack([
        xy[valid[:, j], j].mean(axis=0) if valid[:, j].any() else np.zeros(d)
        for j in range(k)
    ])

    filled = np.where(valid[..., None], xy, mean[None])

    km = KMeans(n_clusters=num_candidates, random_state=seed, n_init=10)
    km.fit(filled.reshape(n, -1))

    centers = km.cluster_centers_.reshape(num_candidates, k, d)
    labels, _ = _masked_nearest(xy, valid, centers)

    changed = 1.0
    it = 0

    for it in range(1, iters + 1):
        filled = np.where(valid[..., None], xy, centers[labels])

        km = KMeans(
            n_clusters=num_candidates, init=centers.reshape(num_candidates, -1),
            n_init=1, max_iter=100, random_state=seed,
        )
        km.fit(filled.reshape(n, -1))

        centers = km.cluster_centers_.reshape(num_candidates, k, d)

        new, _ = _masked_nearest(xy, valid, centers)
        changed = float((new != labels).mean())
        labels = new

        if changed < tol:
            break

    return centers, it, changed


def _resolve_valid(poses, valid, dims, k):
    if valid is None:
        return metrics.joint_valid_mask(poses, dims=dims, num_keypoints=k)

    valid = np.asarray(valid, dtype=bool)

    if valid.shape != (len(poses), k):
        raise ValueError(f"valid 모양이 안 맞는다: {valid.shape} (기대 ({len(poses)}, {k}))")

    return valid


def root_relative(poses, root, dims):
    """(N, K, C) -> 좌표 채널에서 root 관절을 뺀 사본. confidence 채널은 그대로.

    유효 마스크는 이 함수를 부르기 전에 원본에서 구해 둘 것 (root 가 원점이 된다).
    """

    out = np.array(poses, dtype=np.float64, copy=True)

    out[..., :dims] -= out[:, root:root + 1, :dims]

    return out


def candidates_to_model_table(candidates, coord_dims=3, conf=1.0):
    """(Nc, K, dims) -> 모델이 buffer 로 받는 (Nc, K*(dims+1)) 평탄형.

    모델의 pose 벡터는 관절당 (좌표..., confidence) 다. candidate 에는 confidence 가
    없으므로 1.0 으로 채운다 (candidate 는 전부 '관측된 것으로 친다').
    """

    c = np.asarray(candidates, dtype=np.float32)

    if c.ndim != 3 or c.shape[2] != coord_dims:
        raise ValueError(f"candidates 는 (Nc, K, {coord_dims}) 여야 한다: {c.shape}")

    pad = np.full((*c.shape[:2], 1), conf, dtype=np.float32)

    return np.concatenate([c, pad], axis=2).reshape(len(c), -1)
