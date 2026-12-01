import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as L

from wifihpe.model.tcn import TemporalConvNet, default_channels


# 결측 관절은 (0, 0, 0) 으로 들어온다. "원점에 있다"가 아니라 "측정되지 않았다"는 뜻이라
# loss / 지표 양쪽에서 뺀다.
CONF_THRESH = 0.05
EPS = 1e-6

# 학습 설정 (논문 6절). 실험마다 바꾸지 않는 값이다.
DELTA_WEIGHT = 0.1      # 위치 손실 가중치 (분류 손실 가중치는 1)
BONE_WEIGHT = 0.2       # 뼈 길이 손실 (위치 손실에 대한 상대 가중치)
POS_BETA = 5.0          # smooth L1 의 beta (좌표 단위)
WTA_EPS = 0.05          # WTA 에서 winner 아닌 가설이 받는 위치 gradient 비율
VAL_FULL_TEMP = 2.0     # 학습 중 val_mpjpe_full 의 온도 (평가 때는 보정셋에서 고른다)


# ---------------------------------------------------------------------
# 좌표 뷰. 포즈는 관절당 C 채널로 평탄화돼 들어온다: (x, y, z, conf) -> C=4, dims=3.
# ---------------------------------------------------------------------

def _pose_view(pose, k, dims):
    """(..., K*C) 또는 (..., K, C) -> (N, K, C)."""

    if pose.dim() >= 2 and pose.shape[-2] == k and pose.shape[-1] <= 4:
        c = pose.shape[-1]
    else:
        c, rem = divmod(pose.shape[-1], k)

        if rem or c == 0:
            raise ValueError(
                f"포즈 크기 {tuple(pose.shape)} 를 관절 {k}개로 나눌 수 없다 "
                f"(num_keypoints 가 맞는지 확인)"
            )

    if c < dims:
        raise ValueError(f"dims={dims} 인데 좌표 채널이 {c}개뿐이다")

    return pose.reshape(-1, k, c)


def fuse_rx(csi):
    """(B, R, T, S) -> (B, T, R*S)  early fusion. 각 시점에서 링크별 서브캐리어를 이어붙인다."""

    b, r, t, s = csi.shape

    return csi.permute(0, 2, 1, 3).reshape(b, t, r * s)


def joint_valid_mask(gt_pose, num_keypoints, dims=3, conf_thresh=CONF_THRESH, eps=EPS):
    """실제로 측정된 관절만 True 인 (B, K) 마스크."""

    gt = _pose_view(gt_pose, num_keypoints, dims)

    ok = torch.norm(gt[..., :dims], dim=-1) > eps

    if gt.shape[-1] > dims:
        ok = ok & (gt[..., dims] > conf_thresh)

    return ok


def compute_mpjpe(pred_pose, gt_pose, num_keypoints, dims=3, mask=None):
    """pred_pose, gt_pose (B, K*C). mask (B, K) bool, None 이면 gt 에서 만든다."""

    pred = _pose_view(pred_pose, num_keypoints, dims)[..., :dims]
    gt = _pose_view(gt_pose, num_keypoints, dims)[..., :dims]

    error = torch.norm(pred - gt, dim=-1)

    if mask is None:
        mask = joint_valid_mask(gt_pose, num_keypoints, dims)

    if mask.sum() == 0:
        return torch.zeros((), device=error.device)

    return error[mask].mean()


def hypothesis_sigma(hyp, weight, expected=None, num_keypoints=None, dims=3):
    """다가설 가중분산의 제곱근 = 관절별 uncertainty. -> (N, K_joint)

        σ²ⱼ = Σᵢ wᵢ ‖poseᵢⱼ − expectedⱼ‖²

    hyp      (N, K_hyp, pose_dim)
    weight   (N, K_hyp)            softmax(top-K logits)
    expected (N, pose_dim)         없으면 hyp/weight 에서 계산한다
    """

    k = num_keypoints

    n, kh, _ = hyp.shape

    if expected is None:
        expected = (weight.unsqueeze(-1) * hyp).sum(dim=1)

    h = _pose_view(hyp, k, dims)[..., :dims].reshape(n, kh, k, dims)
    e = _pose_view(expected, k, dims)[..., :dims].reshape(n, 1, k, dims)

    var = (weight.unsqueeze(-1) * (h - e).pow(2).sum(dim=-1)).sum(dim=1)

    return var.clamp(min=0).sqrt()


class PoseEstimator(L.LightningModule):
    """코드북 분류 + 잔차 회귀 모델 (논문 6절).

    CSI (B, R, T, S)
      -> early fusion (B, T, R*S) -> TCN -> 중앙 시점 특징 + 시간 평균 -> 256 차원 특징
      -> (1) 사람 슬롯마다 코드북 C 개 중 분류 (cls_head)
         (2) 고른 코드북 자세를 기준으로 한 잔차 (delta_head)
         (3) 절대 root 위치 (root_head, root_joint 가 있을 때). 코드북은 root-relative 다.

    출력 = 상위 K 개 가설 (코드북 자세 + 잔차 + root) 의 확률 가중평균.
    평가의 본 출력은 full_expectation (코드북 전체의 확률 가중평균) 이다.

    학습 때는 1순위 자리에 GT 라벨의 코드북 자세를 쓰고 (teacher forcing), 위치 손실은
    GT 에 가장 가까운 가설에만 건다 (WTA).
    """

    def __init__(
        self,
        candidates=None,
        num_candidates=100,
        window_size=10,
        num_subcarriers=114,
        num_keypoints=17,
        num_rx=3,
        num_persons=1,
        dims=3,
        pose_channels=4,           # (x, y, z, conf)
        skeleton=(),               # 뼈 연결 [(a, b), ...] (뼈 길이 손실)
        root_joint=None,           # 정해지면 root-relative 코드북 + 절대 root head
        topk=1,                    # 가설 수 K. 1 = 직접 회귀 기준선 (코드북 1 개)
        lr=1e-4,
        weight_decay=1e-4,
        label_smoothing=0.0,
        tcn_dropout=0.2,
    ):

        super().__init__()

        if pose_channels not in (dims, dims + 1):
            raise ValueError(
                f"pose_channels 는 dims({dims}) 또는 dims+1 이다 (받은 값 {pose_channels!r})"
            )

        if root_joint is not None and not 0 <= root_joint < num_keypoints:
            raise ValueError(f"root_joint 가 관절 범위 밖이다: {root_joint!r}")

        if not 1 <= topk <= num_candidates:
            raise ValueError(f"topk 는 1..{num_candidates} 여야 한다 (받은 값 {topk!r})")

        # candidates 는 텐서라 hparams 로 저장하지 않는다 (buffer 로 ckpt 에 들어감)
        self.save_hyperparameters(ignore=["candidates"])

        pose_dim = num_keypoints * pose_channels

        self.num_persons = num_persons
        self.num_candidates = num_candidates
        self.pose_dim = pose_dim
        self.pose_channels = pose_channels
        self.dims = dims
        self.topk = topk
        self.root_joint = root_joint
        self.lr = lr
        self.weight_decay = weight_decay

        # ===== 코드북 =====
        if candidates is None:
            # load_from_checkpoint 경로: 값은 state_dict 가 채워준다
            cand = torch.zeros(num_candidates, pose_dim)
        else:
            cand = torch.as_tensor(candidates, dtype=torch.float32).reshape(-1, pose_dim)

            if cand.size(0) != num_candidates:
                raise ValueError(f"num_candidates={num_candidates} 인데 코드북은 {cand.size(0)}개다.")

        self.register_buffer("candidates", cand)

        # 코드북 자세를 delta_head 입력으로 넣을 때 쓰는 정규화 통계
        self.register_buffer("cand_mean", cand.mean(dim=0))
        # 코드북 1개 (= 직접 회귀) 면 표본 표준편차가 nan 이라 1 로 둔다
        self.register_buffer("cand_std", torch.nan_to_num(cand.std(dim=0), nan=1.0).clamp(min=1e-3))

        # 뼈 길이 손실용 연결 인덱스 (학습되는 값이 아니라 저장하지 않는다)
        pairs = [(a, b) for a, b in skeleton if a < num_keypoints and b < num_keypoints]
        self.register_buffer("bone_i", torch.tensor([a for a, _ in pairs], dtype=torch.long), persistent=False)
        self.register_buffer("bone_j", torch.tensor([b for _, b in pairs], dtype=torch.long), persistent=False)

        # ===== 시간 인코더 (TCN) =====
        fused_dim = num_subcarriers * num_rx
        channels = list(default_channels(window_size))

        self.tcn = TemporalConvNet(
            n_in=fused_dim, channels=channels, kernel_size=3, groups=num_rx, dropout=tcn_dropout,
        )

        # 중앙 시점 특징 + 시간 평균
        self.feat_proj = nn.Sequential(nn.Linear(channels[-1] * 2, 256), nn.LeakyReLU())

        print(f"[model] TCN {fused_dim} -> {channels} "
              f"(receptive field {self.tcn.receptive_field}, window {window_size})")

        # ===== (1) 코드북 분류 (슬롯마다) =====
        self.cls_head = nn.Linear(256, num_persons * num_candidates)

        # ===== (2) 잔차 회귀 (코드북 자세 조건부, 슬롯 동시) =====
        self.delta_head = nn.Sequential(
            nn.Linear(256 + num_persons * pose_dim, 256),
            nn.LeakyReLU(),
            nn.Linear(256, num_persons * pose_dim),
        )

        # 초기 출력이 0 -> 학습 시작 시점의 pose 는 정확히 코드북 자세 그 자체
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

        # ===== (3) 절대 root 위치 =====
        # 선형층 하나. 자체 손실은 없고 위치 손실로 학습된다. 가설 K 개가 root 를 공유한다.
        # bias 는 scripts.train 이 학습셋 평균 root 로 채운다 (init_root_bias).
        if root_joint is not None:
            self.root_head = nn.Linear(256, num_persons * dims)
            nn.init.zeros_(self.root_head.weight)
            nn.init.zeros_(self.root_head.bias)
        else:
            self.root_head = None

        # 샘플별 라벨 신뢰도로 가중하기 위해 reduction 을 직접 한다.
        self.ce_loss_fn = nn.CrossEntropyLoss(reduction="none", label_smoothing=label_smoothing)

    # ------------------------------------------------------------------
    # 특징
    # ------------------------------------------------------------------

    def features(self, x):
        """(B, R, T, S) -> (B, 256)"""

        h = self.tcn(fuse_rx(x).transpose(1, 2))         # (B, C, T)

        pooled = torch.cat([h[:, :, h.size(-1) // 2], h.mean(dim=-1)], dim=-1)

        return self.feat_proj(pooled)

    @torch.no_grad()
    def init_root_bias(self, mean_root):
        """root head 의 출발점을 학습셋 평균 root 위치로. mean_root (dims,)"""

        if self.root_head is None:
            raise ValueError("root_joint 가 없는 모델이다")

        m = torch.as_tensor(mean_root, dtype=self.root_head.bias.dtype)

        self.root_head.bias.copy_(m.reshape(1, -1).repeat(self.num_persons, 1).reshape(-1))

    def root_offset(self, feat):
        """(B, 256) -> (B, P, pose_dim). root 위치를 좌표 채널에만 깐 오프셋. root head 가 없으면 0."""

        if self.root_head is None:
            return 0.0

        k, c, d = self.hparams.num_keypoints, self.pose_channels, self.dims

        root = self.root_head(feat).view(len(feat), self.num_persons, 1, d).expand(-1, -1, k, d)

        if c > d:
            root = F.pad(root, (0, c - d))           # confidence 채널은 0

        return root.reshape(len(feat), self.num_persons, k * c)

    # ------------------------------------------------------------------
    # 출력
    # ------------------------------------------------------------------

    def predict(self, x, anchor_idx=None, return_hypotheses=False):
        """-> (logits (B, P, C), pose (B, P, pose_dim), anchor (B, P, pose_dim)[, hyp])

        pose   상위 K 개 가설의 확률 가중평균 (top-K logit 을 재정규화)
        anchor 1순위 가설의 코드북 자세 (root 포함)
        hyp    {'pose' (B, P, K, D), 'weight' (B, P, K), 'anchor' (B, P, K, D), 'index' (B, P, K)}

        anchor_idx (B, P) 가 주어지면 1순위 가설의 코드북 자세를 그것으로 바꾼다 (teacher forcing).
        가설 하나는 P 명분 코드북 자세를 통째로 갖는다 (delta_head 가 P 명을 함께 받는다).
        """

        feat = self.features(x)                          # (B, 256)

        # 검증 때 full_expectation 이 인코더를 다시 안 돌리게 남긴다
        self._feat = feat

        b = feat.size(0)
        p, kh, d = self.num_persons, self.topk, self.pose_dim

        logits = self.cls_head(feat).view(b, p, self.num_candidates)

        index = logits.topk(kh, dim=-1).indices          # (B, P, K) 내림차순

        if anchor_idx is not None:
            index = index.clone()
            index[:, :, 0] = anchor_idx

        anchor = self.candidates[index]                  # (B, P, K, pose_dim)

        # 가중치는 교체 후 인덱스에서 다시 뽑는다
        weight = F.softmax(logits.gather(-1, index), dim=-1)   # (B, P, K)

        anchor_norm = (anchor - self.cand_mean) / self.cand_std

        # (B,P,K,D) -> (B,K,P*D) : 가설축을 배치쪽으로 보내고 사람축을 이어붙인다
        head_in = torch.cat(
            [feat.unsqueeze(1).expand(-1, kh, -1), anchor_norm.permute(0, 2, 1, 3).reshape(b, kh, p * d)],
            dim=-1,
        )

        delta = self.delta_head(head_in).view(b, kh, p, d)

        if self.root_head is not None:
            anchor = anchor + self.root_offset(feat).unsqueeze(2)

        hyp = anchor + delta.permute(0, 2, 1, 3)         # (B, P, K, D)

        pose = (weight.unsqueeze(-1) * hyp).sum(dim=2)   # (B, P, pose_dim)

        out = (logits, pose, anchor[:, :, 0])

        if return_hypotheses:
            out = out + ({'pose': hyp, 'weight': weight, 'anchor': anchor, 'index': index},)

        return out

    def full_expectation(self, feat, temp=VAL_FULL_TEMP):
        """(B, 256) -> (B, P, pose_dim) 코드북 전체의 확률 가중평균 (온도 temp).

        가설 j = 모든 사람 슬롯에 코드북 자세 j (P=1 이면 정확하고, P>1 이면 근사다).
        """

        b = feat.size(0)
        p, n, d = self.num_persons, self.num_candidates, self.pose_dim

        w = F.softmax(self.cls_head(feat).view(b, p, n) / temp, dim=-1)    # (B, P, C)

        anchor_norm = (self.candidates - self.cand_mean) / self.cand_std    # (C, D)

        head_in = torch.cat(
            [feat.unsqueeze(1).expand(-1, n, -1), anchor_norm.repeat(1, p).unsqueeze(0).expand(b, -1, -1)],
            dim=-1,
        )                                                                   # (B, C, 256 + P*D)

        delta = self.delta_head(head_in).view(b, n, p, d)

        pose = self.candidates.view(1, n, 1, d) + delta                      # (B, C, P, D)

        if self.root_head is not None:
            pose = pose + self.root_offset(feat).unsqueeze(1)

        return (w.permute(0, 2, 1).unsqueeze(-1) * pose).sum(dim=1)         # (B, P, D)

    def forward(self, x):
        return self.predict(x)[1]

    # ------------------------------------------------------------------
    # 손실
    # ------------------------------------------------------------------

    def _wta_position_loss(self, hyp, hyp_anchor, reg_target, tgt_mask):
        """winner-take-all 위치 손실. -> (loss, winner (N,), target (N, K, pose_dim))

        K 가설 중 GT 에 가장 가까운 하나에만 위치 gradient 를 주고, 나머지는 WTA_EPS 만큼 받는다.
        winner 판정은 타겟이 실제 값인 관절만으로 한다. 결측 관절의 타겟은 가설마다 자기 코드북 자세다.
        """

        n, kh, _ = hyp.shape
        k, c, d = self.hparams.num_keypoints, self.pose_channels, self.dims

        target = torch.where(
            tgt_mask.reshape(n, 1, k, 1),
            reg_target.reshape(n, 1, k, c),
            hyp_anchor.reshape(n, kh, k, c),
        ).reshape(n, kh, -1)

        with torch.no_grad():
            ph = hyp.reshape(n, kh, k, c)[..., :d]
            gt = reg_target.reshape(n, 1, k, c)[..., :d]

            dist = torch.norm(ph - gt, dim=-1)                  # (N, K, K_joint)
            m = tgt_mask.unsqueeze(1).float()
            per_hyp = (dist * m).sum(-1) / m.sum(-1).clamp(min=1.0)

            winner = per_hyp.argmin(dim=1)                      # (N,)

            w = torch.full_like(per_hyp, WTA_EPS)
            w.scatter_(1, winner.unsqueeze(1), 1.0)

        loss_per = F.smooth_l1_loss(hyp, target, reduction='none', beta=POS_BETA).mean(dim=-1)   # (N, K)

        loss = (w * loss_per).sum() / w.sum().clamp(min=1e-6)

        return loss, winner, target

    def _bone_loss(self, pred, target, joint_mask):
        """뼈 길이 손실. 잔차가 골격을 깨뜨리는 걸 막는다. 양 끝 관절이 모두 유효한 뼈만 센다."""

        if len(self.bone_i) == 0:
            return torch.zeros((), device=pred.device)

        k, d = self.hparams.num_keypoints, self.dims

        p = _pose_view(pred, k, d)[..., :d]
        t = _pose_view(target, k, d)[..., :d]

        lp = torch.norm(p[:, self.bone_i] - p[:, self.bone_j], dim=-1)
        lt = torch.norm(t[:, self.bone_i] - t[:, self.bone_j], dim=-1)

        bone_mask = joint_mask[:, self.bone_i] & joint_mask[:, self.bone_j]

        if bone_mask.sum() == 0:
            return torch.zeros((), device=pred.device)

        return F.smooth_l1_loss(lp[bone_mask], lt[bone_mask], beta=POS_BETA)

    def __step(self, batch, stage):

        csi, gt_pose, reg_target, label, label_weight, sample_id = batch

        batch_size = csi.size(0)

        # 학습은 GT 코드북 자세를 1순위로 (teacher forcing), 검증은 실제 추론 경로대로
        anchor_idx = label.clamp(min=0) if stage == "train" else None

        multi = self.topk > 1

        logits, pred_pose, anchor, hyp = self.predict(csi, anchor_idx=anchor_idx, return_hypotheses=True)

        # 사람 슬롯을 배치 축으로 펼친다. (B, P, ...) -> (B*P, ...)
        label = label.reshape(-1)
        label_weight = label_weight.reshape(-1)
        logits = logits.reshape(-1, self.num_candidates)
        pred_pose = pred_pose.reshape(-1, self.pose_dim)
        anchor = anchor.reshape(-1, self.pose_dim)
        gt_pose = gt_pose.reshape(-1, self.pose_dim)
        reg_target = reg_target.reshape(-1, self.pose_dim)

        hyp_pose = hyp['pose'].reshape(-1, self.topk, self.pose_dim)
        hyp_anchor = hyp['anchor'].reshape(-1, self.topk, self.pose_dim)

        # 사람 없는 슬롯(-1)은 loss/metric 에서 제외
        valid = label >= 0

        if valid.sum() == 0:
            zero = torch.zeros((), device=self.device)
            self.log(f"{stage}_loss", zero, on_epoch=True, prog_bar=True, batch_size=batch_size)
            return zero

        k, d, c = self.hparams.num_keypoints, self.dims, self.pose_channels

        # 라벨 신뢰도 가중 CE (측정된 관절이 적은 포즈는 라벨이 흔들린다)
        gt_mask = joint_valid_mask(gt_pose, k, d)

        ce_per_sample = self.ce_loss_fn(logits[valid], label[valid])
        w = label_weight[valid]
        ce = (ce_per_sample * w).sum() / w.sum().clamp(min=1e-6)

        # 회귀 타겟: 측정된 관절 -> GT (시간 보간 포함), 나머지 -> 코드북 자세 (잔차 0 으로 학습)
        tgt_mask = joint_valid_mask(reg_target, k, d)

        target = torch.where(
            tgt_mask.unsqueeze(-1), reg_target.reshape(-1, k, c), anchor.reshape(-1, k, c)
        ).reshape(gt_pose.shape)

        winner = None

        if multi:
            position, winner, hyp_target = self._wta_position_loss(
                hyp_pose[valid], hyp_anchor[valid], reg_target[valid], tgt_mask[valid],
            )

            # 뼈 손실도 winner 가설에 건다 (기대 pose 에 걸면 가설을 좁히는 압력이 된다)
            sel = winner.view(-1, 1, 1).expand(-1, 1, self.pose_dim)

            bone = self._bone_loss(
                hyp_pose[valid].gather(1, sel).squeeze(1), hyp_target.gather(1, sel).squeeze(1), tgt_mask[valid],
            )
        else:
            position = F.smooth_l1_loss(pred_pose[valid], target[valid], beta=POS_BETA)
            bone = self._bone_loss(pred_pose[valid], target[valid], tgt_mask[valid])

        loss = ce + DELTA_WEIGHT * (position + BONE_WEIGHT * bone)

        self.log(f"{stage}_loss", loss, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log(f"{stage}_ce", ce, on_epoch=True, prog_bar=False, batch_size=batch_size)
        self.log(f"{stage}_pos", position, on_epoch=True, prog_bar=False, batch_size=batch_size)
        self.log(f"{stage}_bone", bone, on_epoch=True, prog_bar=False, batch_size=batch_size)

        if winner is not None:
            # winner 의 평균 순위. 0 에 붙어 있으면 2순위 이하가 한 번도 이기지 못한다는 뜻이다
            self.log(f"{stage}_wta_rank", winner.float().mean(), on_epoch=True, prog_bar=False,
                     batch_size=batch_size)

        if stage == "train":
            return loss

        # ===== 검증 지표 (측정된 관절만) =====
        m = gt_mask[valid]

        self.log("val_acc", (logits[valid].argmax(dim=-1) == label[valid]).float().mean(),
                 on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("val_mpjpe", compute_mpjpe(pred_pose[valid], gt_pose[valid], k, d, mask=m),
                 on_epoch=True, prog_bar=True, batch_size=batch_size)

        # 전체 기대값 출력 (논문의 checkpoint 선택 기준: scripts.train --monitor val_mpjpe_full)
        with torch.no_grad():
            full = self.full_expectation(self._feat).reshape(-1, self.pose_dim)

        self.log("val_mpjpe_full", compute_mpjpe(full[valid], gt_pose[valid], k, d, mask=m),
                 on_epoch=True, prog_bar=False, batch_size=batch_size)

        return loss

    def training_step(self, batch, batch_idx):
        return self.__step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.__step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
