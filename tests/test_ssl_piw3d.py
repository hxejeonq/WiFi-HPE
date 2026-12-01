"""PiW3D 사전학습 데이터 누수 검사.

    python -m tests.test_ssl_piw3d

1) ssl_pretrain 의 piw3d 사전학습 프레임 == scripts.train 런의 train 프레임. 설정:
   본표 (official, 1인, 9프레임), 새 환경 xenv1/2/5 (1프레임), 학습 곡선 train_frac 0.1/0.25/0.5/1.0 (1프레임)
2) 그 프레임 (+ 여러 프레임이면 이웃) 이 채점 셋 (official: 공식 test 목록, xenvK: 환경 K 의 모든 프레임) 을
   하나도 안 보고, 중앙 프레임은 보정셋과 겹치지 않는다. xenvK 는 환경 K 프레임이 하나도 없는지 따로 센다.
3) train_frac < 1 이면 사전학습 셋이 그 부분집합과 정확히 같다 (나머지 train CSI 를 안 본다)
MM-Fi S1 에서 실제 누수가 있었으므로 사전학습 셋을 본 학습 셋과 직접 대조한다.
"""

import argparse
import os
import sys

from wifihpe import config as cfg
from scripts import pretrain_ssl as ssl_pretrain, train as train_script
from wifihpe.data import piw3d


def main_args(**kw):
    a = dict(root=None, split='official', persons='1', calib_frac=0.1, train_frac=1.0, val_on_calib=True,
             seed=0, limit=0, val_limit=0, frames=9, rx=None)
    a.update(kw)
    return argparse.Namespace(**a)


def check(frames=9, split='official', train_frac=1.0):
    root = cfg.PIW3D_ROOT
    if not os.path.exists(os.path.join(piw3d.cache_dir(root), 'test_pose.npz')):
        print('[skip] PiW3D 캐시 없음')
        return
    args = main_args(frames=frames, split=split, train_frac=train_frac)
    train_build, val_build, _, tag = train_script.adapt_piw3d(args)
    main_train = train_build()
    main_val = val_build()                                     # --val-on-calib -> 보정셋
    calib = [tuple(x) for x in args.calib_form['calib_items']]

    tr, cal, te = ssl_pretrain.piw3d_items(root, split, (1,), 0.1, train_frac, 0)
    assert [tuple(x) for x in tr] == [tuple(x) for x in main_train.items], '사전학습 셋 != 본 학습 train 셋'
    assert [tuple(x) for x in cal] == calib == [tuple(x) for x in main_val.items], '보정셋이 다르다'
    assert all(l == 'train' for l, _ in tr)
    if split == 'official':
        assert all(l == 'test' for l, _ in te)
    else:
        env = int(split[4:])
        names = {l: piw3d.list_names(root, l) for l in ('train', 'test')}
        n_env = sum(piw3d.parse_name(names[l][i])[0] == env for l, i in tr)
        assert n_env == 0, f'사전학습 셋에 환경 {env} 프레임 {n_env} 개'
        assert all(piw3d.parse_name(names[l][i])[0] == env for l, i in te)
    if train_frac < 1:
        full, _, _ = ssl_pretrain.piw3d_items(root, split, (1,), 0.1)
        assert len(tr) == int(round(len(full) * train_frac)) and set(tr) <= set(full)

    ds = piw3d.PiW3DDataset(root, tr, num_persons=1, frames=frames, verbose=False)
    rep = ssl_pretrain.piw3d_leak_check(root, ds, cal, te)
    for k in ('center_in_test_list', 'center_in_test', 'center_name_in_test', 'center_in_calib',
              'input_in_test_list', 'input_in_test', 'input_name_in_test'):
        assert rep[k] == 0, (k, rep[k])

    # 검사기가 실제로 잡는지: test 프레임 하나, 보정 프레임 하나를 섞으면 예외
    for bad in (te[0], cal[0]):
        ds_bad = piw3d.PiW3DDataset(root, list(tr[:50]) + [bad], num_persons=1, frames=frames, verbose=False)
        try:
            ssl_pretrain.piw3d_leak_check(root, ds_bad, cal, te)
        except SystemExit:
            pass
        else:
            raise AssertionError(f'누수 검사가 {bad} 를 못 잡았다')

    print(f"[ok] {split} frames {frames} train_frac {train_frac:g} ({tag}): " + ', '.join(f'{k} {v}' for k, v in rep.items()))


if __name__ == '__main__':
    check(9)
    for e in piw3d.ENVS:
        check(1, f'xenv{e}')
    for f in (0.1, 0.25, 0.5, 1.0):
        check(1, train_frac=f)
    sys.exit(0)
