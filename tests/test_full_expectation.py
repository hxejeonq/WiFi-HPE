"""model.full_expectation (candidate 전부의 확률 가중평균).

    python -m tests.test_full_expectation

- 코드북 자세를 하나씩 디코딩해 가중평균한 값과 같다 (MM-Fi 규약, root head 포함)
- 온도가 아주 크면 균등 평균, 아주 작으면 argmax 앵커 디코딩과 같다
"""

import torch

from wifihpe.model.model import PoseEstimator

fails = 0


def check(name, ok):
    global fails
    print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    fails += 0 if ok else 1


def decode_anchor(model, f, idx):
    """코드북 자세 idx (B, P) 에 잔차와 root 를 얹는다. -> (B, P, D)"""
    anchor = model.candidates[idx]
    anchor_norm = (anchor - model.cand_mean) / model.cand_std
    delta = model.delta_head(torch.cat([f, anchor_norm.flatten(start_dim=1)], dim=-1)).view(len(f), model.num_persons, -1)
    return anchor + delta + model.root_offset(f)


torch.manual_seed(0)
NC = 12
cand = torch.randn(NC, 17, 4) * 100
cand[..., 3] = 1.0
cand[:, 0, :3] = 0.0
m = PoseEstimator(
    candidates=cand.reshape(NC, -1), num_candidates=NC, window_size=10, num_subcarriers=114,
    num_keypoints=17, num_rx=3, num_persons=1, dims=3, pose_channels=4, topk=5, root_joint=0,
).eval()

with torch.no_grad():
    # delta / root head 가 0 이 아니도록 흔든다
    for prm in m.parameters():
        prm.add_(torch.randn_like(prm) * 0.05)

    f = torch.randn(6, 256)
    allp = torch.stack([decode_anchor(m, f, torch.full((6, 1), j)) for j in range(NC)], 2)  # (B,P,C,D)
    logits = m.cls_head(f).view(6, 1, NC)

    for t in (0.5, 2.0):
        ref = (torch.softmax(logits / t, -1).unsqueeze(-1) * allp).sum(2)
        check(f"T={t} 앵커별 디코딩 가중평균과 같다", torch.allclose(m.full_expectation(f, t), ref, atol=1e-3))

    check("T 크면 균등 평균", torch.allclose(m.full_expectation(f, 1e6), allp.mean(2), atol=1e-2))
    top = allp.gather(2, logits.argmax(-1)[..., None, None].expand(-1, -1, 1, allp.size(-1))).squeeze(2)
    check("T 작으면 argmax 앵커", torch.allclose(m.full_expectation(f, 1e-4), top, atol=1e-2))

m2 = PoseEstimator(candidates=torch.randn(8, 56), num_candidates=8, window_size=20, num_subcarriers=30,
                   num_keypoints=14, num_rx=9, num_persons=2, topk=3, root_joint=5).eval()
with torch.no_grad():
    check("2인 모양 (B, 2, 56)", m2.full_expectation(torch.randn(3, 256)).shape == (3, 2, 56))

print("FAIL" if fails else "전부 통과")
raise SystemExit(1 if fails else 0)
