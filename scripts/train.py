"""Train the codebook model (or the K=1 direct-regression baseline) on MM-Fi or Person-in-WiFi 3D.

    POSE_TOPK=5 python -m scripts.train mmfi --protocol P1 --split S1 --calib-frac 0.1 --val-on-calib ...
    POSE_TOPK=5 python -m scripts.train piw3d --split official --persons 1 --frames 9 --calib-frac 0.1 --val-on-calib ...

See scripts/reproduce_*.sh for the exact commands behind each table.

Checkpoint selection
--------------------
`--calib-frac 0.1 --val-on-calib` holds out 10% of the training data (calibration split) and selects
the checkpoint on it. Without it, the script refuses to run unless `--select-on-test` is given.

MM-Fi 3D
--------
The codebook is built on root-relative poses and the model has a separate absolute root head,
because MPJPE is measured in absolute coordinates.

Codebook cache
--------------
K-means over the training poses takes a few minutes. The result is cached under
`<RUNS_ROOT>/candidates/` per (dataset, split, size, seed). Delete the cache to rebuild it.
"""

import argparse
import os
import sys

import numpy as np
import pytorch_lightning as L
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from wifihpe import config as cfg
from wifihpe import metrics
from wifihpe.model.model import PoseEstimator
from wifihpe.train_utils import LossHistory, resume_mismatch
from wifihpe.data import mmfi, model_kwargs, piw3d
from wifihpe.model.codebook import (
    assign_labels, build_candidates, candidates_to_model_table, root_relative,
)


CACHE_DIR = os.path.join(cfg.RUNS_ROOT, 'candidates')
MONITOR = 'val_mpjpe_full'     # checkpoint selection and early stopping (calibration split)


# =====================================================================
# 데이터셋별 어댑터
# =====================================================================
# 각 어댑터는 (train_builder, val_builder, dims, tag) 를 돌려준다.
# builder(labels=None, n_valid=None) -> Dataset  (라벨 없이 한 번, 붙여서 한 번)

def adapt_mmfi(args):
    root = args.root or cfg.MMFI_ROOT

    protocol = args.protocol
    split = args.split or 'S1'

    train_form, val_form = mmfi.split_subjects(protocol=protocol, split=split)

    # temperature 보정셋 (학습에서 뗀다). eval 이 run 디렉토리의 calib_form.json 을 읽는다.
    args.calib_form = None
    if args.calib_frac > 0:
        train_form, args.calib_form = mmfi.calib_split(train_form, args.calib_frac)
        n_cal = sum(map(len, args.calib_form.values()))
        print(f"[mmfi] 보정셋 {n_cal} 시퀀스를 train 에서 뗐다 (calib_frac {args.calib_frac})")
    if args.val_on_calib:
        if not args.calib_form:
            raise SystemExit('--val-on-calib 은 --calib-frac > 0 이 필요하다')
        val_form = args.calib_form          # checkpoint·early stopping 을 test 대신 보정셋으로
        print('[mmfi] 학습 중 검증 = 보정셋 (공식 val 은 eval 에서만)')

    def train_build(labels=None, n_valid=None):
        return mmfi.MMFiDataset(
            root, train_form, name=f'mmfi/{protocol}-{split}/train',
            limit=args.limit or None,
            labels=labels, n_valid=n_valid, verbose=labels is None,
        )

    def val_build(labels=None, n_valid=None):
        return mmfi.MMFiDataset(
            root, val_form, name=f'mmfi/{protocol}-{split}/val',
            limit=args.val_limit or None,
            labels=labels, n_valid=n_valid, verbose=labels is None,
        )

    return train_build, val_build, 3, f'mmfi_{protocol}_{split}'


def adapt_piw3d(args):
    """Person-in-WiFi 3D. --split official|xenv1|xenv2|xenv5, --persons 1|12|123."""
    root = args.root or cfg.PIW3D_ROOT

    split = args.split or 'official'
    persons = piw3d.parse_persons(args.persons)
    sp = piw3d.make_split(root, split, persons)
    train_items, val_items = sp['train'], sp['val']

    args.calib_form = None
    if args.calib_frac > 0:
        # 공식 test 는 train 과 같은 녹화의 시간 구간 -> 보정셋도 시간 구간으로
        mode = 'time' if split == 'official' else 'sequence'
        train_items, calib_items = piw3d.calib_split(root, train_items, args.calib_frac, mode=mode)
        args.calib_form = {'calib_items': [list(x) for x in calib_items], 'mode': mode}
        print(f"[piw3d] 보정셋 {len(calib_items)} 프레임을 train 에서 뗐다 "
              f"(calib_frac {args.calib_frac}, {mode} 단위)")
    if args.train_frac < 1.0:
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(len(train_items), int(round(len(train_items) * args.train_frac)), replace=False))
        train_items = [train_items[i] for i in keep]
        print(f"[piw3d] 학습 곡선: train {args.train_frac:g} -> {len(train_items)} 프레임")
    if args.val_on_calib:
        if args.calib_frac <= 0:
            raise SystemExit('--val-on-calib 은 --calib-frac > 0 이 필요하다')
        val_items = calib_items             # checkpoint·early stopping 을 test 대신 보정셋으로
        print('[piw3d] 학습 중 검증 = 보정셋 (공식 test 는 eval 에서만)')

    slots = max(persons)

    def train_build(labels=None, n_valid=None):
        return piw3d.PiW3DDataset(
            root, train_items, num_persons=slots, name=f'piw3d/{split}-p{args.persons}/train',
            labels=labels, n_valid=n_valid,
            limit=args.limit or None, verbose=labels is None, frames=args.frames, rx=args.rx,
        )

    def val_build(labels=None, n_valid=None):
        return piw3d.PiW3DDataset(
            root, val_items, num_persons=slots, name=f'piw3d/{split}-p{args.persons}/val',
            labels=labels, n_valid=n_valid,
            limit=args.val_limit or None, verbose=labels is None, frames=args.frames, rx=args.rx,
        )

    tag = (f'piw3d_{split}_p{args.persons}' + (f'_f{args.frames}' if args.frames > 1 else '')
           + (f"_rx{''.join(map(str, args.rx))}" if args.rx else ''))
    return train_build, val_build, 3, tag


ADAPTERS = {'mmfi': adapt_mmfi, 'piw3d': adapt_piw3d}


# =====================================================================

def codebook_poses(poses, dims, root_joint):
    """candidate 를 만들/배정할 좌표와 유효 마스크. -> (poses, valid)

    유효 마스크는 root 를 빼기 전에 구한다 (빼고 나면 root 가 원점 = 미검출).
    """

    k = poses.shape[1]

    valid = metrics.joint_valid_mask(poses, dims=dims, num_keypoints=k)

    if root_joint is not None:
        poses = root_relative(poses, root_joint, dims)

    return poses, valid


def cached_candidates(tag, poses, num_candidates, dims, seed, rebuild=False,
                      valid=None):
    """candidate + label. 같은 설정이면 디스크에서 읽는다.

    tag 에 좌표 규약(root-relative, 단위)이 들어가 있어야 캐시가 섞이지 않는다.
    """

    os.makedirs(CACHE_DIR, exist_ok=True)

    path = os.path.join(
        CACHE_DIR, f'{tag}_c{num_candidates}_d{dims}_s{seed}_n{len(poses)}.npz'
    )

    if os.path.exists(path) and not rebuild:
        z = np.load(path)

        print(f"[cand] 캐시 사용 {path}")

        return {k: z[k] for k in z.files}

    built = build_candidates(
        poses, num_candidates=num_candidates, dims=dims, seed=seed, valid=valid,
    )

    np.savez(
        path,
        candidates=built['candidates'],
        labels=built['labels'],
        n_valid=built['n_valid'],
    )

    print(f"[cand] 캐시 저장 {path}")

    return built


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset', choices=list(ADAPTERS))
    ap.add_argument('--root', default=None, help='기본은 config 의 <NAME>_ROOT')
    ap.add_argument('--split', default=None,
                    help='MM-Fi: S1 | S2 | S3. Person-in-WiFi 3D: official | xenv1 | xenv2 | xenv5 | xrec0..4')
    ap.add_argument('--persons', default='1',
                    help='Person-in-WiFi 3D 인원 부분집합: 1 | 12 | 123 (슬롯 수 = 최대 인원)')
    ap.add_argument('--rx', type=lambda v: tuple(int(c) for c in v), default=None,
                    help='Person-in-WiFi 3D: 쓸 수신기 (예: 0 / 01). 기본 = 3대 전부 (링크 수 실험)')
    ap.add_argument('--frames', type=int, default=1,
                    help='Person-in-WiFi 3D: 같은 녹화의 앞뒤 프레임을 몇 개 이어 붙일지 (홀수, 중앙 = 라벨 프레임)')
    ap.add_argument('--protocol', default='P1', choices=list(mmfi.PROTOCOLS),
                    help='MM-Fi 동작 부분집합 (본표 = P1)')
    ap.add_argument('--limit', type=int, default=0,
                    help='train 샘플 상한 (0 = 전부)')
    ap.add_argument('--val-limit', type=int, default=0,
                    help='val 샘플 상한 (0 = 전부)')
    ap.add_argument('--num-candidates', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rebuild-candidates', action='store_true')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--label-smoothing', type=float, default=0.1)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--lr', type=float, default=1e-4, help='AdamW 학습률')
    ap.add_argument('--tcn-dropout', type=float, default=0.2)
    ap.add_argument('--init-encoder', default=None,
                    help='TCN encoder from scripts.pretrain_ssl (tcn.* weights)')
    ap.add_argument('--calib-frac', type=float, default=0.0,
                    help='MM-Fi: train 시퀀스 중 이 비율을 temperature 보정셋으로 뗀다')
    ap.add_argument('--val-on-calib', action='store_true',
                    help='학습 중 검증(checkpoint 선택·early stopping)을 test 대신 보정셋으로 (--calib-frac 필요)')
    ap.add_argument('--train-frac', type=float, default=1.0,
                    help='Person-in-WiFi 3D: train 을 무작위로 이 비율만 (학습 곡선, seed 고정)')
    ap.add_argument('--select-on-test', action='store_true',
                    help='allow checkpoint selection on the official val/test split (not used in the paper)')
    args = ap.parse_args()
    if not args.val_on_calib and not args.select_on_test:
        raise SystemExit('Checkpoints would be selected on the test split. Pass --calib-frac 0.1 --val-on-calib '
                         '(as in the paper), or --select-on-test to allow it explicitly.')

    torch.manual_seed(args.seed)

    train_build, val_build, dims, tag = ADAPTERS[args.dataset](args)

    # ---------------- 1. train 로드 + candidate ----------------
    print(f"=== 1. {args.dataset} train 로드 ===")

    raw = train_build()
    print(raw.describe())

    # 모델에 넘길 값 (shape + 좌표 규약). root_joint 가 있으면 root-relative codebook.
    mk = model_kwargs(raw)
    root_joint = mk.get('root_joint')

    raw_poses = raw.pose_array()

    cb_poses, cb_valid = codebook_poses(raw_poses, dims, root_joint)

    # 캐시 이름에 좌표 규약을 넣는다.
    cb_tag = tag + '_kpod'
    if root_joint is not None:
        cb_tag += f'_rr{root_joint}'
    if getattr(raw, 'unit', None):
        cb_tag += f'_{raw.unit}'

    print(f"\n=== 2. candidate {args.num_candidates}개"
          + (f" (root-relative, root=J{root_joint})" if root_joint is not None else "")
          + " ===")

    built = cached_candidates(
        cb_tag, cb_poses, args.num_candidates, dims, args.seed,
        rebuild=args.rebuild_candidates, valid=cb_valid,
    )

    table = candidates_to_model_table(built['candidates'], coord_dims=dims)

    assigned = int((built['labels'] >= 0).sum())

    print(f"  candidate table {table.shape}, 라벨 배정 {assigned}/{len(built['labels'])}")

    # ---------------- 3. 라벨 붙여 재구성 ----------------
    print("\n=== 3. train/val ===")

    labeled = train_build(labels=built['labels'], n_valid=built['n_valid'])

    train_ds = labeled

    # val 에도 train 에서 만든 codebook 을 그대로 붙여 라벨을 배정한다.
    # 라벨을 -1 로 두면 안 된다: model.__step 이 `valid = label >= 0` 으로
    # 사람 없는 슬롯을 거르는데, 전부 -1 이면 유효 슬롯이 0 이라 검증 지표를
    # 통째로 건너뛴다. val_mpjpe 가 안 나오니 EarlyStopping 이 그 자리에서 죽는다.
    #
    # codebook 은 train 에서만 만들어지므로 누수가 아니다. val GT 로 최근접
    # candidate 를 찾는 것뿐이고 그 GT 는 어차피 MPJPE 에 쓴다.
    val_raw = val_build()

    val_poses, val_valid = codebook_poses(val_raw.pose_array(), dims, root_joint)

    val_assigned = assign_labels(
        val_poses, built['candidates'], dims=dims, valid=val_valid
    )

    val_ds = val_build(
        labels=val_assigned['labels'], n_valid=val_assigned['n_valid']
    )

    n_ok = int((val_assigned['labels'] >= 0).sum())

    print(f"  공식 split: train {len(train_ds)} / val {len(val_ds)}")
    print(f"  val 라벨 배정 {n_ok}/{len(val_ds)} (train codebook 그대로)")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ---------------- 4. 모델 ----------------
    print(f"\n=== 4. PoseEstimator (K={cfg.POSE_TOPK}, dims={dims}) ===")

    model = PoseEstimator(
        candidates=table,
        num_candidates=len(table),
        topk=cfg.POSE_TOPK,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
        lr=args.lr,
        tcn_dropout=args.tcn_dropout,
        **mk,
    )

    if root_joint is not None:
        # root head 출발점 = train 평균 root 위치. 0 에서 시작하면 첫 수백 step 이
        # 사람을 카메라 앞 3m 로 옮기는 데 다 쓰인다. train 통계라 누수가 아니다.
        # 다인 데이터(Person-in-WiFi 3D)는 빈 슬롯이 0 이라 사람 있는 슬롯만 평균낸다.
        present = cb_valid[:, root_joint]
        mean_root = raw_poses[present, root_joint, :dims].mean(axis=0)
        model.init_root_bias(mean_root)
        print(f"  root head bias <- train 평균 root {np.round(mean_root, 1).tolist()}")

    if args.init_encoder:
        sd = torch.load(args.init_encoder, map_location='cpu')
        own = model.state_dict()
        bad = [k for k in sd if k not in own or own[k].shape != sd[k].shape]
        if bad:
            raise SystemExit(f"[init] 사전학습 가중치가 모델과 안 맞는다 ({len(bad)}개, 예: {bad[:3]})")
        model.load_state_dict(sd, strict=False)
        print(f"  사전학습 인코더 {args.init_encoder}: {len(sd)}개 텐서 (tcn.*) 불러옴")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  model_kwargs {mk}")
    print(f"  trainable parameters {n_params:,}")

    # ---------------- 5. 학습 ----------------
    run_dir = f'{tag}_c{args.num_candidates}{cfg.run_suffix()}'

    output_dir = cfg.pose_output_dir(run_dir=run_dir)
    loss_dir = os.path.join(output_dir, 'loss')

    os.makedirs(loss_dir, exist_ok=True)

    if getattr(args, 'calib_form', None):
        import json

        with open(os.path.join(output_dir, 'calib_form.json'), 'w', encoding='utf-8') as f:
            json.dump(args.calib_form, f, indent=1)

    print(f"\n=== 5. 학습 -> {output_dir} ===")

    callbacks = [
        ModelCheckpoint(
            monitor=MONITOR, mode='min', save_top_k=5, save_last=True,
            filename='{epoch}-{' + MONITOR + ':.8f}', dirpath=output_dir, verbose=True,
        ),
        LossHistory(loss_dir),
        EarlyStopping(
            monitor=MONITOR, mode='min', patience=30, min_delta=0.05,
            check_finite=True, verbose=True,
        ),
    ]

    trainer = L.Trainer(
        # 로그를 런 디렉토리에 둔다. 기본값(cwd/lightning_logs/version_N)은 동시에 시작한 런끼리
        # 같은 version 폴더를 잡아 CSV 열이 섞여 죽는다 (root 손실 런과 일반 런이 겹쳐 실제로 죽었다).
        default_root_dir=output_dir,
        max_epochs=args.epochs,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        log_every_n_steps=10,
        callbacks=callbacks,
    )

    checkpoint = os.path.join(output_dir, 'last.ckpt')

    if os.path.exists(checkpoint):
        reasons = resume_mismatch(checkpoint, model)

        if reasons:
            raise SystemExit(
                f"[train] {checkpoint} 은 지금과 다른 구조다:\n"
                + '\n'.join(f'    - {r}' for r in reasons)
                + "\n\n  POSE_RUN_TAG 를 바꾸거나 위 *.ckpt 를 지울 것."
            )

        print(f"[train] resuming from {checkpoint}")

        trainer.fit(model, train_loader, val_loader, ckpt_path=checkpoint)
    else:
        trainer.fit(model, train_loader, val_loader)

    return 0


if __name__ == '__main__':
    sys.exit(main())
