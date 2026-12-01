"""MM-Fi 3D 검증: root-relative 코드북 / pose_channels / skeleton / root head / 학습 step.

    python -m tests.test_mmfi3d

실데이터 없이 MM-Fi 모양(1인, 17관절 x (x,y,z,conf), mm, csi (3, 10, 114))의 가짜 배치로 확인한다.
"""

import numpy as np
import torch

from wifihpe.model.model import PoseEstimator
from wifihpe.data import mmfi
from wifihpe.model.codebook import (
    assign_labels, build_candidates, candidates_to_model_table, root_relative,
)

torch.manual_seed(0)
np.random.seed(0)

K, C, DIMS = 17, 4, 3
NC = 8
B, R, T, S = 6, 3, 10, 114

fails = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def fake_poses(n):
    """mm 단위 H36M 비슷한 포즈. pelvis 를 (x, y, z) 로 돌아다니게 한다."""

    rest = np.random.randn(K, 3) * 200.0
    rest[0] = 0.0

    root = np.stack([
        np.random.randn(n) * 190.0,
        np.random.randn(n) * 80.0,
        3000.0 + np.random.randn(n) * 120.0,
    ], axis=1)

    xyz = rest[None] + np.random.randn(n, K, 3) * 30.0 + root[:, None]
    xyz[:, 0] = root

    conf = np.ones((n, K, 1))

    return np.concatenate([xyz, conf], axis=2).astype(np.float32)   # (n, K, 4)


# ------------------------------------------------------------------
# 1. root-relative codebook
# ------------------------------------------------------------------
poses = fake_poses(200)

valid = np.ones((200, K), dtype=bool)
rel = root_relative(poses, mmfi.ROOT_JOINT, DIMS)

check("root_relative: root 좌표가 0", np.abs(rel[:, 0, :3]).max() == 0.0)
check("root_relative: conf 채널은 그대로", np.array_equal(rel[..., 3], poses[..., 3]))
check("root_relative: 원본을 안 건드린다", np.abs(poses[:, 0, 0]).max() > 0)

try:
    build_candidates(rel, num_candidates=NC, dims=DIMS, verbose=False)
    check("valid 없이 root-relative 를 넣으면 막힌다 (root 가 원점 = 미검출)", False)
except ValueError:
    check("valid 없이 root-relative 를 넣으면 막힌다 (root 가 원점 = 미검출)", True)

built = build_candidates(rel, num_candidates=NC, dims=DIMS, verbose=False, valid=valid)

check("valid= 를 주면 전부 complete 로 군집", built['complete_ratio'] == 1.0)
check("라벨 전부 배정", (built['labels'] >= 0).all())

va = assign_labels(rel[:20], built['candidates'], dims=DIMS, valid=valid[:20])
check("assign_labels 도 valid= 를 받는다", np.array_equal(va['labels'], built['labels'][:20]))

table = candidates_to_model_table(built['candidates'], coord_dims=DIMS)
check("model table (NC, 17*4)", table.shape == (NC, K * C), table.shape)


# ------------------------------------------------------------------
# 2. 모델: pose_channels=4 + root head
# ------------------------------------------------------------------
def make(topk=1, root_joint=mmfi.ROOT_JOINT, **kw):
    return PoseEstimator(
        candidates=table, num_candidates=NC, window_size=T, num_subcarriers=S,
        num_keypoints=K, num_rx=R, num_persons=1, dims=DIMS, pose_channels=C,
        topk=topk, skeleton=mmfi.H36M_PAIRS, root_joint=root_joint, **kw,
    )


m = make()
m.init_root_bias(poses[:, 0, :3].mean(0))

check("pose_dim = 17*4", m.pose_dim == K * C, m.pose_dim)
check("뼈 = H36M 16개", len(m.bone_i) == 16, len(m.bone_i))
check("root head 출력 = P*dims", m.root_head.out_features == DIMS)

csi = torch.rand(B, R, T, S)
logits, pose, anchor = m.predict(csi)

cand = m.candidates[logits.argmax(-1)]                     # (B, 1, D) root-relative
mean_root = torch.as_tensor(poses[:, 0, :3].mean(0))

# 초기 상태: delta=0, root head weight=0 -> pose = 앵커 + 평균 root (좌표 채널만)
exp = cand.view(B, 1, K, C).clone()
exp[..., :3] += mean_root
check("초기 pose = root-relative 앵커 + 평균 root",
      torch.allclose(pose.view(B, 1, K, C), exp, atol=1e-3),
      float((pose.view(B, 1, K, C) - exp).abs().max()))
check("root 는 conf 채널에 안 더해진다",
      torch.allclose(pose.view(B, 1, K, C)[..., 3], cand.view(B, 1, K, C)[..., 3]))
check("반환 anchor 도 절대 좌표 (root 포함)",
      torch.allclose(anchor.view(B, 1, K, C)[..., 0, :3], mean_root.expand(B, 1, 3), atol=1e-3))

# root_joint=None 이면 root head 가 없다
m0 = make(root_joint=None)
check("root_joint=None -> root_head 없음", m0.root_head is None)
check("root_joint=None -> state_dict 에 root_head 키 없음",
      not any(k.startswith('root_head') for k in m0.state_dict()))


# ------------------------------------------------------------------
# 3. 학습 step (K=1, K=5) 이 돌고 gradient 가 root head 까지 간다
# ------------------------------------------------------------------
gt = torch.from_numpy(poses[:B]).reshape(B, 1, K * C)
label = torch.from_numpy(built['labels'][:B]).reshape(B, 1)
w = torch.ones(B, 1)
batch = (csi, gt, gt.clone(), label, w, torch.arange(B))

for topk in (1, 5):
    mk = make(topk=topk)
    mk.init_root_bias(poses[:, 0, :3].mean(0))

    loss = mk.training_step(batch, 0)
    loss.backward()

    g = mk.root_head.weight.grad
    check(f"K={topk}: loss 유한", bool(torch.isfinite(loss)), float(loss))
    check(f"K={topk}: root head 에 gradient", g is not None and float(g.abs().sum()) > 0)

    # 검증 step 은 self.log 를 부르므로 Trainer 없이 부르면 경고만 난다. 값만 본다.
    mk.eval()
    with torch.no_grad():
        mk.validation_step(batch, 0)


# ------------------------------------------------------------------
# 4. 잘못된 조합은 막힌다
# ------------------------------------------------------------------
for name, kw in [
    ("pose_channels=2 (dims=3 보다 작다)", dict(pose_channels=2)),
    ("pose_channels=5", dict(pose_channels=5)),
    ("root_joint=17 (범위 밖)", dict(root_joint=17)),
]:
    try:
        args = dict(
            candidates=None, num_candidates=NC, window_size=T, num_subcarriers=S,
            num_keypoints=K, num_rx=R, num_persons=1, dims=DIMS,
            pose_channels=C,
        )
        args.update(kw)
        PoseEstimator(**args)
        check(f"막힘: {name}", False)
    except ValueError:
        check(f"막힘: {name}", True)


print()
print("MM-Fi 3D " + ("전부 통과." if not fails else f"실패 {len(fails)}건: {fails}"))
raise SystemExit(1 if fails else 0)
