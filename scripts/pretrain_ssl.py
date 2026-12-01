"""자세 모델 TCN 인코더의 자기지도 사전학습 (masked reconstruction, 라벨 안 씀).

    python -m scripts.pretrain_ssl mmfi --split S2 --out runs/ssl/mmfi_S2.pt
    python -m scripts.train mmfi --split S2 --init-encoder runs/ssl/mmfi_S2.pt ...

DT-Pose 의 1단계(마스킹 복원)와 같은 발상. 입력 (B, R, T, S) 를 model.fuse_rx 로 (B, T, F=R*S) 로 펴고,
(시점, 서브캐리어 6개 묶음) 단위로 mask_ratio 만큼 0 으로 가린 뒤, PoseEstimator 와 같은 구조·같은 키 이름
(`tcn.*`)의 TemporalConvNet 이 낸 시점별 특징에 1x1 conv 를 붙여 가린 값을 복원한다 (손실 = 가린 위치 MSE).
저장은 `tcn.*` 가중치만 → scripts.train --init-encoder 가 strict=False 로 불러온다.

--contrast w > 0: 복원에 더해 대조 학습(InfoNCE, SimCLR 식)을 건다. 같은 샘플에 서로 다른 가림·증강을
준 두 버전의 (시간 평균 TCN 특징 → projector) 가 배치 안 다른 샘플보다 서로 가깝게.

데이터 (평가 셋은 쓰지 않는다):
    mmfi   : --split 의 train 피험자 x P3(27 동작) 전부 (자세 학습은 P1 14 동작만 쓰므로 데이터가 ~2배)
             S1 은 동작마다 피험자를 따로 섞으므로 P3-S1 train 과 P1-S1 test 가 겹친다 (P1-S1 test 조합
             112 개 중 88 개). 그래서 S1 은 27 동작 전부에서 --protocol 의 S1 test 조합만 뺀다 (P3 이면 S1 test 조합 전부를 뺀다).
    piw3d  : scripts.train piw3d 본표 런과 같은 train 프레임. --split 의 train 목록 x --persons,
             --calib-frac 의 보정셋(공식 분할이면 시간 구간, seed 100 고정)을 뺀 나머지. 공식 test 목록은 안 본다.
             --frames 도 본표와 같아야 TCN 모양이 맞는다 (본표 9).
                 python -m scripts.pretrain_ssl piw3d --split official --persons 1 --frames 9                      --calib-frac 0.1 --epochs 30 --mask-ratio 0.8 --contrast 1.0 --seed 0 --out runs/ssl/piw3d_p1_f9_hard_s0.pt
             누수 검사(piw3d_leak_check)를 돌리고 결과를 <out>.items.json 에 남긴다.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wifihpe import config as cfg
from wifihpe.model.model import fuse_rx
from wifihpe.model.tcn import TemporalConvNet, default_channels
import json

from wifihpe.data import mmfi, piw3d

BLOCK = 6


class MaskedTCN(nn.Module):
    def __init__(self, num_rx, num_sub, window, dropout=0.2):
        super().__init__()
        fused = num_rx * num_sub
        self.tcn = TemporalConvNet(n_in=fused, channels=list(default_channels(window)), kernel_size=3,
                                   groups=num_rx, dropout=dropout)
        c = self.tcn_out_channels(window)
        self.dec = nn.Conv1d(c, fused, 1)
        self.proj = nn.Sequential(nn.Linear(c, 256), nn.ReLU(), nn.Linear(256, 128))

    @staticmethod
    def tcn_out_channels(window):
        return list(default_channels(window))[-1]

    def forward(self, x, return_feat=False):    # x (B, F, T)
        h = self.tcn(x)
        rec = self.dec(h)
        if return_feat:
            return rec, self.proj(h.mean(-1))
        return rec


def info_nce(z1, z2, temp):
    """SimCLR NT-Xent. z1, z2 (B, D) -> 손실 (두 방향 평균)"""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / temp
    n = z1.size(0)
    sim.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def augment(x):
    """샘플별 진폭 스케일 + 잡음 (입력 크기에 비례)"""
    sc = 1 + 0.1 * torch.randn(x.size(0), 1, 1, device=x.device)
    return x * sc + 0.05 * x.std() * torch.randn_like(x)


def piw3d_items(root, split, persons, calib_frac, train_frac=1.0, frac_seed=0):
    """scripts.train.adapt_piw3d 와 같은 규칙으로 (사전학습 프레임, 보정셋 프레임, 채점 프레임) 을 만든다.

    train_frac < 1 (학습 곡선): scripts.train 과 같은 rng (default_rng(seed)) 로 뽑은 부분집합만 쓴다.
    frac_seed 는 그 학습 런의 --seed 와 같아야 한다.
    """
    sp = piw3d.make_split(root, split, persons)
    train_items, test_items = sp['train'], sp['val']
    calib_items = []
    if calib_frac > 0:
        mode = 'time' if split == 'official' else 'sequence'
        train_items, calib_items = piw3d.calib_split(root, train_items, calib_frac, mode=mode)
    if train_frac < 1.0:
        rng = np.random.default_rng(frac_seed)
        keep = np.sort(rng.choice(len(train_items), int(round(len(train_items) * train_frac)), replace=False))
        train_items = [train_items[i] for i in keep]
    return train_items, calib_items, test_items


def piw3d_leak_check(root, ds, calib_items, test_items):
    """사전학습 셋이 채점 셋·보정셋 프레임을 하나라도 보는지 센다. 중앙 프레임이 겹치면 예외.

    여러 프레임 입력이면 이웃 프레임(같은 목록·같은 녹화)의 CSI 도 입력에 들어가므로 그것도 센다.
    채점 셋(공식 test 목록) 과 겹치면 예외, 보정셋 이웃은 본 학습과 같은 조건이라 개수만 보고한다.
    """
    names = {l: piw3d.list_names(root, l) for l in ('train', 'test')}
    key = lambda it: (it[0], int(it[1]))
    pre = set(key(it) for it in ds.items)
    cal = set(key(it) for it in calib_items)
    test = set(key(it) for it in test_items)
    test_names = set(names[l][i] for l, i in test)
    pre_names = set(names[l][i] for l, i in pre)
    rep = {
        'n_pretrain': len(pre), 'n_calib': len(cal), 'n_test': len(test),
        'center_in_test_list': sum(l == 'test' for l, _ in pre),
        'center_in_test': len(pre & test),
        'center_name_in_test': len(pre_names & test_names),
        'center_in_calib': len(pre & cal),
    }
    used = set(pre)
    if getattr(ds, 'frames', 1) > 1:
        # _nbr 는 그 샘플 목록(l) 안의 위치다
        for (l, _), row in zip(ds.items, ds._nbr):
            for k in row:
                used.add((l, int(k)))
    used_names = set(names[l][i] for l, i in used)
    rep.update({
        'frames': int(getattr(ds, 'frames', 1)),
        'input_frames_total': len(used),
        'input_in_test_list': sum(l == 'test' for l, _ in used),
        'input_in_test': len(used & test),
        'input_name_in_test': len(used_names & test_names),
        'input_in_calib': len(used & cal),
        'samples_with_calib_neighbor': (int(sum(any((l, int(k)) in cal for k in row)
                                                for (l, _), row in zip(ds.items, ds._nbr)))
                                        if getattr(ds, 'frames', 1) > 1 else 0),
    })
    bad = {k: rep[k] for k in ('center_in_test_list', 'center_in_test', 'center_name_in_test', 'center_in_calib',
                               'input_in_test_list', 'input_in_test', 'input_name_in_test') if rep[k]}
    if bad:
        raise SystemExit(f"[ssl] 누수: 사전학습 셋이 채점/보정 프레임을 본다 {bad}")
    return rep


def build_data(args):
    args.leak_report = None
    if args.dataset == 'piw3d':
        root = args.root or cfg.PIW3D_ROOT
        persons = piw3d.parse_persons(args.persons)
        fs = args.seed if args.frac_seed is None else args.frac_seed
        tr, cal, te = piw3d_items(root, args.split, persons, args.calib_frac, args.train_frac, fs)
        ds = piw3d.PiW3DDataset(root, tr, num_persons=max(persons), name=f'ssl/piw3d_{args.split}_p{args.persons}',
                                frames=args.frames, verbose=False)
        args.leak_report = piw3d_leak_check(root, ds, cal, te)
        args.leak_report['items'] = [[l, int(i)] for l, i in tr]
        desc = (f"PiW3D {args.split} 인원 {args.persons} train"
                + (f" {args.train_frac:g} 부분집합 (seed {fs})" if args.train_frac < 1 else '') + f" (보정셋 {len(cal)} 프레임 제외, test {len(te)} 안 봄), "
                f"프레임 {args.frames}")
        return ds, desc
    if args.dataset == 'mmfi':
        tr_form, _ = mmfi.split_subjects('P3', args.split)
        if args.split == 'S1' and args.protocol != 'P3':
            _, te_form = mmfi.split_subjects(args.protocol, 'S1')
            tr_form = {}
            for s in mmfi.ALL_SUBJECTS:
                acts = [a for a in mmfi.ALL_ACTIONS if a not in te_form.get(s, [])]
                if acts:
                    tr_form[s] = acts
        tag = args.split if args.protocol == 'P3' else f'{args.split}_{args.protocol}'
        ds = mmfi.MMFiDataset(cfg.MMFI_ROOT, tr_form, name=f'ssl/{tag}', verbose=False)
        n_pair = sum(len(v) for v in tr_form.values())
        desc = f"MM-Fi {args.split} ({args.protocol} test 제외) train {len(tr_form)}명 · (피험자, 동작) {n_pair} 개"
    return ds, desc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset', choices=['mmfi', 'piw3d'])
    ap.add_argument('--split', default=None, help='mmfi: S1|S2|S3 (기본 S1), piw3d: official|xenvK (기본 official)')
    ap.add_argument('--root', default=None, help='piw3d 데이터 루트 (기본 config.PIW3D_ROOT)')
    ap.add_argument('--persons', default='1', help='piw3d: 본표와 같게 (1인 = 1)')
    ap.add_argument('--frames', type=int, default=9, help='piw3d: 입력 프레임 수 (본표 9)')
    ap.add_argument('--calib-frac', type=float, default=0.1, help='piw3d: same as scripts.train --calib-frac')
    ap.add_argument('--train-frac', type=float, default=1.0,
                    help='piw3d: same as scripts.train --train-frac (pre-train only on that subset)')
    ap.add_argument('--frac-seed', type=int, default=None, help='piw3d --train-frac 부분집합 seed (기본 --seed)')
    ap.add_argument('--workers', type=int, default=0, help='DataLoader num_workers')
    ap.add_argument('--protocol', default=None, choices=['P1', 'P2', 'P3'],
                    help='mmfi S1 (required): leave out the S1 test (subject, action) pairs of this protocol. '
                         'S2/S3 always use the training subjects x all 27 actions')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--mask-ratio', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--contrast', type=float, default=1.0, help='InfoNCE weight added to the reconstruction loss (paper: 1.0)')
    ap.add_argument('--temp', type=float, default=0.1, help='InfoNCE 온도')
    args = ap.parse_args()
    if args.dataset == 'mmfi' and args.split == 'S1' and args.protocol is None:
        raise SystemExit('mmfi --split S1 needs --protocol (P1|P2|P3): its S1 test pairs are left out of pre-training. '
                         'Without it the encoder would see test CSI.')
    if args.protocol is None:
        args.protocol = 'P3'
    if args.split is None:
        args.split = 'official' if args.dataset == 'piw3d' else 'S1'

    torch.manual_seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    t0 = time.time()
    ds, desc = build_data(args)
    csi0 = ds[0][0]
    R, T, S = csi0.shape
    if args.leak_report:
        print('[ssl] 누수 검사 통과: ' + ', '.join(f'{k} {v}' for k, v in args.leak_report.items() if k != 'items'),
              flush=True)
    print(f"[ssl] {desc}: {len(ds)} 샘플, 입력 (R={R}, T={T}, S={S}), mask {args.mask_ratio:.0%}, "
          f"contrast {args.contrast} (로드 {time.time() - t0:.0f}s)", flush=True)

    model = MaskedTCN(R, S, T).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0)

    Fdim = R * S
    nblk = int(np.ceil(Fdim / BLOCK))

    for ep in range(args.epochs):
        model.train()
        tot, tot_c, n = 0.0, 0.0, 0

        def masked(v):
            blk = torch.rand(v.size(0), nblk, T, device=dev) < args.mask_ratio
            return blk.repeat_interleave(BLOCK, dim=1)[:, :Fdim]          # (B, F, T)

        for csi, *_ in loader:
            x = fuse_rx(csi.to(dev).float()).transpose(1, 2)            # (B, F, T)
            x = torch.nan_to_num(x)
            if args.contrast > 0:
                m1, m2 = masked(x), masked(x)
                rec1, z1 = model(augment(x).masked_fill(m1, 0.0), return_feat=True)
                rec2, z2 = model(augment(x).masked_fill(m2, 0.0), return_feat=True)
                # 입력 분산으로 나눠 복원 손실을 '평균으로 찍기 = 1' 척도로 (대조 손실과 자릿수를 맞춘다)
                rloss = 0.5 * (F.mse_loss(rec1[m1], x[m1]) + F.mse_loss(rec2[m2], x[m2])) / x.var().clamp_min(1e-8)
                closs = info_nce(z1, z2, args.temp)
                loss = rloss + args.contrast * closs
                tot_c += closs.item() * len(x)
            else:
                mask = masked(x)
                rec = model(x.masked_fill(mask, 0.0))
                rloss = loss = F.mse_loss(rec[mask], x[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += rloss.item() * len(x)
            n += len(x)
        sched.step()
        print(f"  ep {ep:2d} 복원 손실 {tot / n:.5f}" + (f"  대조 손실 {tot_c / n:.4f}" if args.contrast > 0 else ""),
              flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({k: v for k, v in model.state_dict().items() if k.startswith('tcn.')}, args.out)
    print(f"[saved] {args.out}", flush=True)
    if args.leak_report:
        with open(args.out + '.items.json', 'w', encoding='utf-8') as f:
            json.dump({'args': {k: v for k, v in vars(args).items() if k != 'leak_report'},
                       **args.leak_report}, f)
        print(f"[saved] {args.out}.items.json", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
