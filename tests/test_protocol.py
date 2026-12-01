"""wifihpe.protocol: R1 Hungarian 1:1 + 존재 확률 임계값."""

import os
import tempfile

import numpy as np

from wifihpe import protocol

J = 14


class APPROX:
    def __init__(self, v, abs=1e-6):
        self.v, self.tol = v, abs

    def __eq__(self, x):
        return abs(float(x) - self.v) <= self.tol


def person(x, z=3000.0):
    p = np.zeros((J, 3))
    p[:, 0] = x
    p[:, 1] = np.arange(J) * 50.0      # 모양이 있어야 PA 가 정의된다
    p[:, 2] = z
    return p


def test_hungarian_beats_greedy():
    # greedy 는 가장 가까운 쌍 (A, p0)=10 부터 잡아 B 를 먼 p1 (50) 에 묶는다.
    # Hungarian 은 합을 최소화해 (A, p1)=20 + (B, p0)=20
    real = np.stack([person(0), person(30)])
    pred = np.stack([person(10), person(-20)])
    m = protocol.match_one_to_one(real, pred)
    assert m['n_miss'] == 0 and m['n_fp'] == 0
    assert m['gt_err'].sum() == APPROX(20 + 20)
    assert protocol.official_greedy(real, pred).sum() == APPROX(10 + 50)


def test_extra_predictions_are_counted_not_free():
    real = person(0)[None]
    pred = np.stack([person(500), person(5), person(-400)])
    m = protocol.match_one_to_one(real, pred)
    assert m['gt_err'][0] == APPROX(5)
    assert m['n_fp'] == 2


def test_threshold_drops_low_score_and_counts_miss():
    real = np.stack([person(0), person(1000)])
    pred = np.stack([person(0), person(1000)])
    m = protocol.match_one_to_one(real, pred, score=[0.9, 0.2], thr=0.5)
    assert m['n_miss'] == 1 and m['n_fp'] == 0
    assert np.isnan(m['gt_err'][1]) and m['assign'][1] == -1


def test_nan_joints_ignored():
    g = person(0)
    g[3] = np.nan
    p = person(10)
    p[3] = 1e6                           # 결측 관절의 예측은 무엇이든 상관없다
    m = protocol.match_one_to_one(g[None], p[None])
    assert m['gt_err'][0] == APPROX(10)


def test_roundtrip_and_threshold_selection():
    tmp = tempfile.mkdtemp()
    # 프레임마다 정답 1명 (score 0.9) + 가짜 1명 (score 0.3). 0.3 < thr <= 0.9 가 최적
    gt, gf, pr, pf, sc = [], [], [], [], []
    for f in range(20):
        gt.append(person(f * 10.0)); gf.append(f)
        pr.append(person(f * 10.0 + 3)); pf.append(f); sc.append(0.9)
        pr.append(person(f * 10.0 + 800)); pf.append(f); sc.append(0.3)
    path = os.path.join(tmp, 'p.npz')
    protocol.save_pred(path, gt, gf, pr, pf, sc, n_frames=21)     # 마지막 프레임은 비어 있다

    frames = protocol.load_frames(path)
    assert len(frames) == 21 and len(frames[-1][0]) == 0

    thr, _ = protocol.select_threshold(frames)
    assert 0.3 < thr <= 0.9

    r = protocol.evaluate(frames, thr)
    assert r['mpjpe'] == APPROX(3, abs=1e-3)
    assert r['n_fp'] == 0 and r['miss_rate'] == 0
    assert r['pa_mpjpe'] == APPROX(0, abs=1e-3)
    # 공식 규약은 score 를 보지 않고 가장 가까운 예측을 고른다
    assert r['official'] == APPROX(3, abs=1e-3)

    r0 = protocol.evaluate(frames, 0.0)
    assert r0['n_fp'] == 20 and r0['fp_per_frame'] == APPROX(20 / 21)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f"[ok] {t.__name__}")
    print("protocol 전부 통과.")
