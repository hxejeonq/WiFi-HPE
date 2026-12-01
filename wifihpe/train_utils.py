"""Training helpers shared by scripts.train: loss-history callback and resume check."""

import json
import os

import pytorch_lightning as L
import torch


HISTORY_KEYS = [
    "train_loss", "train_ce", "train_pos", "train_bone", "train_wta_rank",
    "val_loss", "val_ce", "val_pos", "val_bone", "val_wta_rank",
    "val_acc", "val_mpjpe", "val_mpjpe_full",
]


# 이어서 학습 (last.ckpt) 안전장치: 층 이름과 모양이 지금 모델과 같은지 미리 본다.
def resume_mismatch(checkpoint_path, model):
    """이어받을 수 없는 이유 문자열들. 이어받아도 되면 빈 리스트."""

    # hparams 에 텐서가 아닌 값이 있어서 weights_only=True 로는 못 읽는다
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    saved = ckpt.get("state_dict", {})
    now = model.state_dict()

    def sample(keys):
        keys = sorted(keys)
        head = ", ".join(keys[:3])
        return f"{head} ..." if len(keys) > 3 else head

    reasons = []

    missing = [k for k in now if k not in saved]
    unexpected = [k for k in saved if k not in now]
    reshaped = [
        k for k in now
        if k in saved and tuple(saved[k].shape) != tuple(now[k].shape)
    ]

    if missing:
        reasons.append(f"체크포인트에 없는 층 {len(missing)}개: {sample(missing)}")

    if unexpected:
        reasons.append(f"지금 모델에 없는 층 {len(unexpected)}개: {sample(unexpected)}")

    for key in reshaped:
        reasons.append(
            f"모양이 다른 층 {key}: "
            f"체크포인트={tuple(saved[key].shape)} != 지금={tuple(now[key].shape)}"
        )

    return reasons


class LossHistory(L.Callback):
    def __init__(self, save_dir):
        super().__init__()

        self.path = os.path.join(save_dir, "loss_history.json")

        self.history = {key: [] for key in HISTORY_KEYS}

        # 이어서 학습하는 경우 기록을 이어 쓴다
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                self.history.update(json.load(f))

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.history, f)

    def _collect(self, trainer, prefix):
        for key in self.history:
            if not key.startswith(prefix):
                continue

            value = trainer.callback_metrics.get(key)

            if value is not None:
                self.history[key].append(
                    value.cpu().item() if hasattr(value, "cpu") else float(value)
                )

        self.save()

    def on_train_epoch_end(self, trainer, pl_module):
        self._collect(trainer, "train")

    def on_validation_epoch_end(self, trainer, pl_module):
        self._collect(trainer, "val")


