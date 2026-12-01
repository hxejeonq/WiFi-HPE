"""metrics.py (numpy) 와 model.py 의 torch MPJPE.

    python -m tests.test_metrics

포즈는 3D + confidence: (K, 4) = (x, y, z, conf).
"""

import numpy as np
import torch

from wifihpe import metrics
from wifihpe.model.model import compute_mpjpe as t_mpjpe

K = 17
FAIL = []


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


rng = np.random.default_rng(0)


def make_pose():
    xyz = rng.normal(scale=300.0, size=(K, 3)) + np.array([0.0, 0.0, 3000.0])
    return np.concatenate([xyz, np.ones((K, 1))], axis=1)                  # (K, 4)


def rot3(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


kw = {'dims': 3, 'num_keypoints': K}
gt = make_pose()
f = lambda a: a.reshape(-1)

print("\n--- MPJPE ---")
check("같은 포즈 -> 0", metrics.compute_mpjpe(f(gt), f(gt), **kw) == 0.0)

shift = gt.copy()
shift[:, :3] += np.array([30.0, 40.0, 0.0])                                 # 관절마다 50
check("모든 관절 50 이동 -> 50", abs(metrics.compute_mpjpe(f(gt), f(shift), **kw) - 50.0) < 1e-9)

holed = gt.copy()
holed[[2, 5, 9]] = 0.0                                                      # 미측정 관절
bad = gt.copy()
bad[[2, 5, 9], :3] = 9999.0
check("미측정 관절은 빠진다", metrics.compute_mpjpe(f(holed), f(bad), **kw) == 0.0)
check("mask=False 면 전 관절", metrics.compute_mpjpe(f(holed), f(bad), mask=False, **kw) > 100.0)

low = gt.copy()
low[4, 3] = 0.01
bad4 = gt.copy()
bad4[4, :3] += 1000.0
check("confidence 가 낮은 관절도 빠진다", metrics.compute_mpjpe(f(low), f(bad4), **kw) == 0.0)

print("\n--- PA-MPJPE ---")
moved = gt.copy()
moved[:, :3] = 1.7 * (gt[:, :3] @ rot3(37.0).T) + np.array([120.0, -80.0, 50.0])
check("회전+이동+스케일 -> MPJPE > 0", metrics.compute_mpjpe(f(gt), f(moved), **kw) > 10.0)
check("회전+이동+스케일 -> PA-MPJPE ~= 0", metrics.compute_pa_mpjpe(f(gt), f(moved), **kw) < 1e-6)
check("with_scale=False 면 크기 차이가 남는다", metrics.compute_pa_mpjpe(f(gt), f(moved), with_scale=False, **kw) > 1.0)

flipped = gt.copy()
flipped[:, 0] = -flipped[:, 0]
check("거울상은 흡수되지 않는다", metrics.compute_pa_mpjpe(f(gt), f(flipped), **kw) > 1.0)

noisy = gt.copy()
noisy[:, :3] += rng.normal(scale=8.0, size=(K, 3))
check("형태가 다르면 PA-MPJPE > 0", metrics.compute_pa_mpjpe(f(gt), f(noisy), **kw) > 1.0)
check("미측정 관절은 정렬·채점에서 빠진다", metrics.compute_pa_mpjpe(f(holed), f(bad), **kw) < 1e-6)

few = np.zeros((K, 4))
few[[0, 1, 2], :3] = rng.normal(size=(3, 3))
few[[0, 1, 2], 3] = 1.0
check("유효 관절이 dims+1 개 미만이면 NaN", np.isnan(metrics.compute_pa_mpjpe(f(few), f(few), **kw)))

batch_gt = np.stack([f(gt), f(gt)])
batch_pred = np.stack([f(gt), f(moved)])
check("배치 평균", metrics.compute_pa_mpjpe(batch_gt, batch_pred, **kw) < 1e-6)
check("reduce=None -> (N,)", metrics.compute_pa_mpjpe(batch_gt, batch_pred, reduce=None, **kw).shape == (2,))

print("\n--- numpy (gt, pred) vs torch (pred, gt) ---")
g = np.stack([f(make_pose()) for _ in range(8)])
g[0, 16:20] = 0.0                                                           # 관절 4 미측정
p = g + rng.normal(scale=20.0, size=g.shape) * (np.arange(g.shape[1]) % 4 != 3)
n_np = np.mean([metrics.compute_mpjpe(g[i], p[i], **kw) for i in range(8)])
n_t = np.mean([float(t_mpjpe(torch.from_numpy(p[i:i + 1]), torch.from_numpy(g[i:i + 1]), K, 3)) for i in range(8)])
check("포즈별 MPJPE 평균이 같다", abs(n_np - n_t) < 1e-6, f"{n_np:.6f} vs {n_t:.6f}")

print()
print("metrics " + ("전부 통과." if not FAIL else f"실패 {len(FAIL)}건: {FAIL}"))
raise SystemExit(1 if FAIL else 0)
