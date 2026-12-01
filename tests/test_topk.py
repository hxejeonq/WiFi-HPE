"""검증: top-K 다가설 / WTA 위치손실 / per-joint σ / 학습 step.

    python -m tests.test_topk

Person-in-WiFi 3D 모양 (2인, 14관절 x (x,y,z,conf), csi (9, 20, 30), root 5) 의 가짜 배치로 본다.
"""

import torch
import torch.nn.functional as F

from wifihpe.model import model as M
from wifihpe.model.model import PoseEstimator, hypothesis_sigma

torch.manual_seed(0)

K, C, P = 14, 4, 2
D = K * C
B, R, T, S = 4, 9, 20, 30
NC, KH = 50, 5

fails = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


cand = torch.randn(NC, K, C) * 200
cand[..., 3] = 1.0
cand[:, 5, :3] = 0.0                                   # root-relative
cand = cand.reshape(NC, D)


def make(topk):
    return PoseEstimator(candidates=cand, num_candidates=NC, window_size=T, num_subcarriers=S,
                         num_keypoints=K, num_rx=R, num_persons=P, dims=3, pose_channels=C,
                         skeleton=[(0, 1), (2, 4), (4, 8)], root_joint=5, topk=topk)


csi = torch.rand(B, R, T, S)
gt_pose = torch.randn(B, P, K, C) * 200
gt_pose[..., 3] = 1.0
gt_pose = gt_pose.reshape(B, P, D)
label = torch.randint(0, NC, (B, P))
batch = (csi, gt_pose, gt_pose.clone(), label, torch.ones(B, P), torch.arange(B))

m1, m5 = make(1), make(KH)
with torch.no_grad():                                  # 잔차·root head 가 0 이 아니도록 흔든다
    for prm in m1.parameters():
        prm.add_(torch.randn_like(prm) * 0.01)
m5.load_state_dict(m1.state_dict())                    # K 는 파라미터 모양을 안 바꾼다
m1.eval()
m5.eval()

# ------------------------------------------------------------------
# 1. 출력 구조
# ------------------------------------------------------------------
with torch.no_grad():
    logits1, pose1, anchor1 = m1.predict(csi)
    logits5, pose5, anchor5, hyp = m5.predict(csi, return_hypotheses=True)

check("모양 logits (B, P, C) / pose (B, P, D)", logits5.shape == (B, P, NC) and pose5.shape == (B, P, D))
check("가설 모양 (B, P, K, D)", hyp['pose'].shape == (B, P, KH, D))
check("가설 가중치 합 = 1", torch.allclose(hyp['weight'].sum(-1), torch.ones(B, P), atol=1e-6))
check("가중치는 내림차순", bool((hyp['weight'][..., :-1] >= hyp['weight'][..., 1:] - 1e-7).all()))
check("기대 pose = Σ wᵢ·poseᵢ", torch.allclose(pose5, (hyp['weight'].unsqueeze(-1) * hyp['pose']).sum(2), atol=1e-4))
check("1순위 가설 == topk=1 의 pose", torch.allclose(hyp['pose'][:, :, 0], pose1, atol=1e-4))
check("반환 anchor 는 1순위 가설의 코드북 자세", torch.allclose(anchor5, hyp['anchor'][:, :, 0]))
check("logits 는 K 와 무관", torch.equal(logits5, logits1))
check("root 는 conf 채널에 안 더해진다",
      torch.allclose(anchor5.view(B, P, K, C)[..., 3], torch.ones(B, P, K)))

with torch.no_grad():
    _, _, _, hyp_tf = m5.predict(csi, anchor_idx=label, return_hypotheses=True)
check("teacher forcing 시 1순위 인덱스 = GT 라벨", torch.equal(hyp_tf['index'][..., 0], label))
check("teacher forcing 이 2순위 이하를 안 건드린다", torch.equal(hyp_tf['index'][..., 1:], hyp['index'][..., 1:]))
check("teacher forcing 후 가중치는 교체된 인덱스 기준",
      torch.allclose(hyp_tf['weight'], F.softmax(logits5.gather(-1, hyp_tf['index']), -1)))

# ------------------------------------------------------------------
# 2. per-joint σ
# ------------------------------------------------------------------
hp, hw = hyp['pose'].reshape(-1, KH, D), hyp['weight'].reshape(-1, KH)
sigma = hypothesis_sigma(hp, hw, num_keypoints=K, dims=3)
e = (hw.unsqueeze(-1) * hp).sum(1).view(-1, 1, K, C)[..., :3]
naive = (hw.view(-1, KH, 1) * ((hp.view(-1, KH, K, C)[..., :3] - e) ** 2).sum(-1)).sum(1).sqrt()
check("σ 모양 (N, 관절)", sigma.shape == (B * P, K))
check("σ == 직접 계산", torch.allclose(sigma, naive, atol=1e-4))
check("K=1 이면 σ=0", bool((hypothesis_sigma(hp[:, :1], torch.ones(len(hp), 1), num_keypoints=K, dims=3) == 0).all()))

# ------------------------------------------------------------------
# 3. WTA 위치손실
# ------------------------------------------------------------------
N = 6
tgt_mask = torch.ones(N, K, dtype=torch.bool)
reg = torch.rand(N, K, C) * 300
reg[..., 3] = 1.0
reg = reg.reshape(N, D)

for j in (0, KH - 1):
    h = torch.rand(N, KH, D) * 300 + 100
    h[:, j] = reg
    _, winner, _ = m5._wta_position_loss(h, torch.zeros_like(h), reg, tgt_mask)
    check(f"winner = GT 와 같은 가설 ({j})", bool((winner == j).all()))

h = (torch.rand(N, KH, D) * 300 + 100).requires_grad_(True)
loss_e, winner_e, _ = m5._wta_position_loss(h, torch.zeros_like(h.detach()), reg, tgt_mask)
loss_e.backward()
loser = torch.ones(N, KH, dtype=torch.bool)
loser.scatter_(1, winner_e.unsqueeze(1), False)
check("winner 아닌 가설도 gradient 를 받는다 (WTA_EPS)", bool((h.grad[loser].abs().sum(-1) > 0).all()))
check("winner 가 더 큰 gradient 를 받는다", h.grad[~loser].abs().mean() > h.grad[loser].abs().mean())

part = torch.zeros(N, K, dtype=torch.bool)
part[:, :K // 2] = True
h = torch.rand(N, KH, D) * 10 + 500
h[:, 1] = reg
h0 = reg.clone().reshape(N, K, C)
h0[:, :K // 2, :3] += 100.0                            # 가설0 은 관측 관절에서만 어긋난다
h[:, 0] = h0.reshape(N, D)
_, w_part, _ = m5._wta_position_loss(h, torch.zeros_like(h), reg, part)
check("winner 판정은 관측 관절만 본다", bool((w_part == 1).all()), f"winner={w_part.tolist()}")

check("학습 상수 (논문 6절)", (M.DELTA_WEIGHT, M.BONE_WEIGHT, M.POS_BETA, M.WTA_EPS) == (0.1, 0.2, 5.0, 0.05))

# ------------------------------------------------------------------
# 4. 학습/검증 step
# ------------------------------------------------------------------
for kh in (1, KH):
    m = make(kh)
    m.init_root_bias(torch.tensor([0.0, 0.0, 1000.0]))
    m.train()
    loss = m.training_step(batch, 0)
    loss.backward()
    grads = [p.grad for p in m.delta_head.parameters() if p.grad is not None]
    check(f"K={kh} training_step + backward", torch.isfinite(loss) and any(g.abs().sum() > 0 for g in grads),
          f"loss {loss.item():.3f}")
    check(f"K={kh} root head 에 gradient", m.root_head.weight.grad is not None
          and float(m.root_head.weight.grad.abs().sum()) > 0)
    m.eval()
    with torch.no_grad():
        vloss = m.validation_step(batch, 0)
    check(f"K={kh} validation_step", torch.isfinite(vloss))

# ------------------------------------------------------------------
# 5. 잘못된 K 는 막힌다
# ------------------------------------------------------------------
blocked = []
for bad in (0, -1, NC + 1):
    try:
        make(bad)
    except ValueError:
        blocked.append(bad)
check("범위 밖 topk 는 막힌다", len(blocked) == 3, f"막힌 값 {blocked}")

print()
print("top-K " + ("전부 통과." if not fails else f"실패 {len(fails)}건: {fails}"))
raise SystemExit(1 if fails else 0)
