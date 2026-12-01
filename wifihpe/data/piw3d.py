"""Person-in-WiFi 3D (CVPR 2024) 어댑터. 보조 벤치마크.

    데이터: https://aiotgroup.github.io/Person-in-WiFi-3D/  (Kaggle xjtuqianbo/wiception3d)

디렉토리:

    <PIW3D_ROOT>/{train_data,test_data}/
        {train,test}_data_list.txt   프레임 이름 목록 (train 89,946 / test 7,824 = CVPR 판)
        csi/<name>.mat               h5 (v7.3), 'csi_out' complex -> (수신기 3, 안테나 3, 서브캐리어 30, 패킷 20)
        keypoint/<name>.npy          (사람 N, 14, 3) 미터

프레임 이름 `S{환경}{인원}_{시퀀스}_{프레임}`: 환경 1·2·5, 인원 1·2·3. 프레임은 연속.
공식 test 는 train 과 같은 녹화의 시간 구간이다 (in-domain). 환경 교차는 우리가 정의한다:
`xenv{K}` = 환경 K 의 모든 프레임(train+test 목록)을 val, 나머지 환경의 train 목록을 train.

우리 규약
---------
    csi   (R, T, S) = (링크 9, 패킷 20, 서브캐리어 30) 진폭. 프레임마다 min-max (MM-Fi 로더와 같은 규칙)
    pose  (P, 14, 4) = (x, y, z, conf) mm. 사람 없는 슬롯은 0 + conf 0 (-> label -1, 손실·지표에서 빠짐)
          슬롯 순서 = 골반(양 hip 중점) x 오름차순. (다인 Hungarian 매칭은 모델 쪽 일)

관절 (데이터로 판정, z 가 수직·아래로 +):
    0 목  1 머리  2 R어깨 3 L어깨  4 R팔꿈치 6 L팔꿈치  8 R손목 10 L손목
    5 R엉덩이 7 L엉덩이  9 R무릎 11 L무릎  12 R발목 13 L발목
    공식 평가의 root=[5,7] 이 양 hip 이다. 우리 모델은 root 를 관절 하나로 받으므로 5(R hip) 를 쓴다
    (codebook 을 몸 기준 좌표로 만드는 용도라 강체 이동이면 어느 관절이든 같다).

CSI 캐시
--------
h5 .mat 9.8 만 개를 매 epoch 열 수 없으므로 split 마다 한 번 만든다 (float16, mmap):

    python -m scripts.prepare_piw3d [--workers 8]

    <root>/../_cache/<CACHE_VERSION>/{train,test}_amp.npy    (N, 9, 20, 30)
                                    {train,test}_pose.npz   poses (N, 3, 14, 3) m, count (N,), names (N,)
"""

import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset


NUM_KEYPOINTS = 14
MAX_PERSONS = 3
UNIT_SCALE = 1000.0          # m -> mm
UNIT = 'mm'
ROOT_JOINT = 5               # R hip (공식 root = 양 hip 5, 7)
HIP_JOINTS = (5, 7)

SKELETON = [
    (1, 0), (0, 2), (0, 3),             # 머리-목-어깨
    (2, 4), (4, 8), (3, 6), (6, 10),    # 팔
    (2, 5), (3, 7), (5, 7),             # 몸통
    (5, 9), (9, 12), (7, 11), (11, 13), # 다리
]
PCK_NORM_PAIR = (2, 7)       # R어깨 ~ L엉덩이 (MM-Fi 와 같은 정의)
TORSO_MIN = 50.0

RAW_SHAPE = (3, 3, 30, 20)   # (rx, ant, subcarrier, packet)
NUM_LINKS = 9
WINDOW = 20
NUM_SUB = 30

ENVS = (1, 2, 5)
CACHE_VERSION = 'piw3d_v1'

NAME_RE = re.compile(r'^S(\d)(\d)_(\d+)_(\d+)$')


def parse_name(name):
    """'S23_04_120' -> (환경 2, 인원 3, 시퀀스 4, 프레임 120)"""
    m = NAME_RE.match(name)
    if not m:
        raise ValueError(f"Person-in-WiFi 3D 프레임 이름이 아니다: {name!r}")
    return tuple(int(g) for g in m.groups())


def list_names(root, split):
    with open(os.path.join(root, f'{split}_data', f'{split}_data_list.txt')) as f:
        return [l.split()[0] for l in f if l.strip()]


def cache_dir(root):
    return os.path.join(os.path.dirname(os.path.abspath(root)), '_cache', CACHE_VERSION)


# ---------------------------------------------------------------------
# 전처리
# ---------------------------------------------------------------------

def read_raw_csi(path):
    """h5 .mat -> (3, 3, 30, 20) complex128 (공식 wifi_pose.py 와 같은 축)"""
    import h5py

    with h5py.File(path, 'r') as f:
        c = f['csi_out'][()]
    return (c['real'] + 1j * c['imag']).transpose(3, 2, 1, 0)


def csi_features(c):
    """(3, 3, 30, 20) complex -> amp (9, 20, 30) f32, 프레임마다 min-max"""
    c = np.nan_to_num(c.astype(np.complex128))
    links = c.reshape(NUM_LINKS, NUM_SUB, WINDOW)                    # (9, S, T)

    amp = np.abs(links)
    lo, hi = amp.min(), amp.max()
    if hi > lo:
        amp = (amp - lo) / (hi - lo)

    return amp.transpose(0, 2, 1).astype(np.float32)


def _feat_one(args):
    root, split, name = args
    return csi_features(read_raw_csi(os.path.join(root, f'{split}_data', 'csi', name + '.mat')))


def build_cache(root, workers=8):
    from multiprocessing import Pool

    out = cache_dir(root)
    os.makedirs(out, exist_ok=True)

    for split in ('train', 'test'):
        names = list_names(root, split)

        poses = np.zeros((len(names), MAX_PERSONS, NUM_KEYPOINTS, 3), np.float32)
        count = np.zeros(len(names), np.int8)
        for i, n in enumerate(names):
            k = np.load(os.path.join(root, f'{split}_data', 'keypoint', n + '.npy'))
            count[i] = len(k)
            poses[i, :len(k)] = k
        np.savez(os.path.join(out, f'{split}_pose.npz'), poses=poses, count=count, names=np.array(names))

        amp = np.lib.format.open_memmap(os.path.join(out, f'{split}_amp.tmp.npy'), 'w+', np.float16,
                                        (len(names), NUM_LINKS, WINDOW, NUM_SUB))
        jobs = [(root, split, n) for n in names]
        with Pool(workers) as pool:
            for i, a in enumerate(pool.imap(_feat_one, jobs, chunksize=64)):
                amp[i] = a
                if (i + 1) % 10000 == 0 or i + 1 == len(names):
                    print(f"  [{split}] {i + 1}/{len(names)}", flush=True)
        amp.flush()
        del amp
        os.replace(os.path.join(out, f'{split}_amp.tmp.npy'), os.path.join(out, f'{split}_amp.npy'))
    print(f"[piw3d] 캐시 -> {out}")


# ---------------------------------------------------------------------
# 분할
# ---------------------------------------------------------------------

XREC_FOLDS = 5
SPLITS = ('official',) + tuple(f'xenv{e}' for e in ENVS) + tuple(f'xrec{f}' for f in range(XREC_FOLDS))


def make_split(root, split='official', persons=(1, 2, 3)):
    """-> {'train': [(list, idx), ...], 'val': [...]}  list = 'train'|'test', idx = 그 목록 안 위치."""
    if split not in SPLITS:
        raise ValueError(f"split 은 {SPLITS} 중 하나 (받은 값 {split!r})")

    parts = {}
    for lst in ('train', 'test'):
        parts[lst] = [(i,) + parse_name(n) for i, n in enumerate(list_names(root, lst))]

    keep = lambda p: p[2] in persons                                  # p = (i, env, npers, seq, frame)

    if split == 'official':
        tr = [('train', p[0]) for p in parts['train'] if keep(p)]
        va = [('test', p[0]) for p in parts['test'] if keep(p)]
    elif split.startswith('xrec'):
        # 같은 환경, 새 녹화: 환경마다 1인 녹화를 seed 0 으로 섞어 5 fold 에 돌아가며 배정.
        # fold f 의 test = 그 fold 녹화의 모든 프레임 (공식 train·test 목록 둘 다), train = 나머지 녹화.
        f = int(split[4:])
        recs = sorted({(p[1], p[2], p[3]) for lst in ('train', 'test') for p in parts[lst] if p[2] == 1})
        fold_of = {}
        for env in sorted({r[0] for r in recs}):
            envr = [r for r in recs if r[0] == env]
            for k, j in enumerate(np.random.RandomState(0).permutation(len(envr))):
                fold_of[envr[j]] = k % XREC_FOLDS
        allp = [(lst, p) for lst in ('train', 'test') for p in parts[lst] if keep(p) and p[2] == 1]
        tr = [(lst, p[0]) for lst, p in allp if fold_of[(p[1], p[2], p[3])] != f]
        va = [(lst, p[0]) for lst, p in allp if fold_of[(p[1], p[2], p[3])] == f]
    else:
        env = int(split[4:])
        tr = [('train', p[0]) for p in parts['train'] if keep(p) and p[1] != env]
        va = [(lst, p[0]) for lst in ('train', 'test') for p in parts[lst] if keep(p) and p[1] == env]
    return {'train': tr, 'val': va}


def calib_split(root, items, frac, seed=100, mode='sequence'):
    """train items -> (train, calib). 보정셋은 채점 셋과 같은 방식으로 떼야 T 가 맞는다.

    mode='sequence' : 시퀀스(환경·인원·시퀀스) 를 통째로 frac 만큼 뗀다 -> 환경 교차(xenv) 용
    mode='time'     : 시퀀스마다 연속된 시간 구간 하나(길이 frac)를 뗀다 -> 공식 분할용.
                      공식 test 가 train 과 같은 녹화의 시간 구간이라 시퀀스 단위로
                      떼면 보정셋이 test 보다 훨씬 어려워 T 가 과하게 커진다 (실측 T=10, 기대값 출력 악화).
    """
    if not 0 < frac < 1:
        raise ValueError(f"frac 은 (0, 1) 이다 (받은 값 {frac!r})")
    if mode not in ('sequence', 'time'):
        raise ValueError(f"mode 는 sequence | time (받은 값 {mode!r})")
    names = {lst: list_names(root, lst) for lst in ('train', 'test')}
    parsed = [parse_name(names[l][i]) for l, i in items]
    seq = [p[:3] for p in parsed]
    rng = np.random.RandomState(seed)

    if mode == 'sequence':
        uniq = sorted(set(seq))
        cal = set(uniq[j] for j in rng.permutation(len(uniq))[:max(1, int(round(frac * len(uniq))))])
        is_cal = [s in cal for s in seq]
    else:
        by_seq = {}
        for j, (s, p) in enumerate(zip(seq, parsed)):
            by_seq.setdefault(s, []).append((p[3], j))
        is_cal = [False] * len(items)
        for s in sorted(by_seq):
            frames = sorted(by_seq[s])
            n = int(round(frac * len(frames)))
            if n < 1 or n >= len(frames):
                continue
            start = rng.randint(0, len(frames) - n + 1)
            for _, j in frames[start:start + n]:
                is_cal[j] = True

    tr = [it for it, c in zip(items, is_cal) if not c]
    ca = [it for it, c in zip(items, is_cal) if c]
    return tr, ca


# ---------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------

class PiW3DDataset(Dataset):
    """Person-in-WiFi 3D -> 6-tuple 규약 (wifihpe/data/base.py, MMFiDataset 과 같은 모양).

        csi        (9 [+위상], 20, 30)
        keypoints  (P, 14*4)   (x, y, z, conf) mm, 빈 슬롯은 0
        target     (P, 14*4)
        label      (P,) int64  candidate 없으면 / 빈 슬롯이면 -1
        weight     (P,) float32
        sample_id  int
    """

    coord_dims = 3
    num_keypoints = NUM_KEYPOINTS
    skeleton = SKELETON
    pck_pair = PCK_NORM_PAIR
    torso_min = TORSO_MIN
    root_joint = ROOT_JOINT
    unit = UNIT

    def __init__(self, root, items, num_persons=MAX_PERSONS, name='piw3d',
                 labels=None, n_valid=None, limit=None, verbose=True, unit_scale=UNIT_SCALE,
                 frames=1, rx=None):
        cdir = cache_dir(root)
        if not os.path.exists(os.path.join(cdir, 'test_pose.npz')):
            raise FileNotFoundError(f"캐시가 없다: {cdir}\n-> python -m scripts.prepare_piw3d")

        self.root, self.name = root, name
        # 수신기 일부만 쓰기 (보충자료의 링크 수 실험): rx = (0,) 이면 수신기 0 의 안테나 3개 링크만
        self.rx = tuple(sorted(rx)) if rx else None
        self._links = [r * RAW_SHAPE[1] + a for r in self.rx for a in range(RAW_SHAPE[1])] if self.rx else None
        self.num_persons = int(num_persons)
        self.unit_scale = float(unit_scale)
        self.items = list(items)[:limit] if limit else list(items)
        if not self.items:
            raise ValueError(f"[{name}] 프레임이 하나도 없다")

        self._cdir = cdir
        self._amp = {}                                                     # mmap 은 worker 마다 연다
        # NpzFile 은 [] 할 때마다 zip 에서 배열을 다시 읽으므로 한 번에 꺼내 둔다
        pose = {}
        for l in ('train', 'test'):
            with np.load(os.path.join(cdir, f'{l}_pose.npz')) as z:
                pose[l] = {k: z[k] for k in z.files}

        n = len(self.items)
        P = self.num_persons
        poses = np.zeros((n, P, NUM_KEYPOINTS, 4), np.float32)
        names = []
        for j, (l, i) in enumerate(self.items):
            c = int(pose[l]['count'][i])
            if c > P:
                raise ValueError(f"{pose[l]['names'][i]} 는 {c}명인데 슬롯이 {P}개다 (persons 필터 확인)")
            xyz = pose[l]['poses'][i, :c] * self.unit_scale                  # (c, 14, 3)
            order = np.argsort(xyz[:, list(HIP_JOINTS), 0].mean(1), kind='stable')
            poses[j, :c, :, :3] = xyz[order]
            poses[j, :c, :, 3] = 1.0
            names.append(str(pose[l]['names'][i]))
        self.poses = poses
        self.names = names
        self.sample_count = (poses[..., 3].max(-1) > 0).sum(1).astype(np.int64)

        parsed = [parse_name(s) for s in names]
        self.sample_env = np.array([p[0] for p in parsed], np.int64)
        seq_of = {}
        self.sample_recording = np.array([seq_of.setdefault(p[:3], len(seq_of)) for p in parsed], np.int32)
        self.sample_window_idx = np.array([p[3] for p in parsed], np.int64)
        self.sample_segment = self.sample_recording.copy()

        self.labels = (np.full((n, P), -1, np.int64) if labels is None
                       else np.asarray(labels, np.int64).reshape(n, P))
        nv = np.full((n, P), NUM_KEYPOINTS) if n_valid is None else np.asarray(n_valid).reshape(n, P)
        self.weights = np.where(self.labels >= 0, nv / NUM_KEYPOINTS, 0.0).astype(np.float32)

        # 여러 프레임 입력: 같은 목록·같은 녹화 안의 앞뒤 프레임을 시간 축으로 이어 붙인다.
        # 중앙 = 라벨 프레임. 녹화 구간 끝에서는 있는 프레임 중 가장 가까운 것으로 채운다.
        # 공식 test 는 test 목록 안에서만 이웃을 찾으므로 train CSI 를 보지 않는다.
        if frames < 1 or frames % 2 == 0:
            raise ValueError(f"frames 는 홀수 (받은 값 {frames})")
        self.frames = int(frames)
        if self.frames > 1:
            pos = {}
            for l in ('train', 'test'):
                for i, nm in enumerate(pose[l]['names']):
                    e, p_, s, f = parse_name(str(nm))
                    pos.setdefault((l, e, p_, s), {})[f] = i
            half = self.frames // 2
            nbr = np.zeros((n, self.frames), np.int64)
            for j, (l, i) in enumerate(self.items):
                e, p_, s, f = parse_name(names[j])
                seq = pos[(l, e, p_, s)]
                avail = np.array(sorted(seq))
                for k, d in enumerate(range(-half, half + 1)):
                    g = f + d
                    if g not in seq:
                        g = int(avail[np.argmin(np.abs(avail - g))])
                    nbr[j, k] = seq[g]
            self._nbr = nbr

        self.num_rx = len(self._links) if self._links else NUM_LINKS
        self.window_size, self.num_subcarriers = WINDOW * self.frames, NUM_SUB
        self.pose_channels = 4
        self.pose_dim = NUM_KEYPOINTS * 4

        if verbose:
            cnt = np.bincount(self.sample_count, minlength=P + 1)[1:]
            print(f"[piw3d] {name}: {n} frames, 인원 {dict(enumerate(cnt.tolist(), 1))}, "
                  f"csi ({self.num_rx}, {self.window_size}, {NUM_SUB}) [프레임 {self.frames}"
                  + (f", rx {list(self.rx)}" if self.rx else '') + f"], 슬롯 {P}")

    def _arr(self, store, lst, kind):
        a = store.get(lst)
        if a is None:
            a = np.load(os.path.join(self._cdir, f'{lst}_{kind}.npy'), mmap_mode='r')
            store[lst] = a
        return a

    def _csi_one(self, l, i):
        x = np.asarray(self._arr(self._amp, l, 'amp')[i], np.float32)
        if self._links:
            x = x[self._links]
        return x                                                            # (C, 20, 30)

    def _csi(self, idx):
        l, i = self.items[idx]
        if self.frames == 1:
            return self._csi_one(l, i)
        return np.concatenate([self._csi_one(l, k) for k in self._nbr[idx]], axis=1)   # (C, 20*F, 30)

    def describe(self):
        assigned = self.labels >= 0
        return (f"[{self.name}] {len(self)} frames\n"
                f"  csi        ({self.num_rx}, {self.window_size}, {self.num_subcarriers})\n"
                f"  keypoints  {self.num_persons} x {NUM_KEYPOINTS} x 4ch (x, y, z, conf) mm\n"
                f"  labels     {int(assigned.sum())}/{int((self.poses[..., 3].max(-1) > 0).sum())} 사람 배정")

    def pose_array(self):
        """candidate 생성용 (N*P, 14, 4). 빈 슬롯은 0 (-> 유효 관절 0 -> 라벨 -1)."""
        return self.poses.reshape(-1, NUM_KEYPOINTS, 4)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        pose = self.poses[idx].reshape(self.num_persons, self.pose_dim)
        return (torch.from_numpy(self._csi(idx)).float(),
                torch.from_numpy(pose).float(),
                torch.from_numpy(pose.copy()).float(),
                self.labels[idx].copy(),
                self.weights[idx].copy(),
                idx)


def official_mpjpe(real, pred):
    """공식 wifi_pose.py calc_mpjpe(root=[5,7]) 를 numpy 로 옮김. 단위는 입력 그대로 (우리는 mm).

    real (n, 14, 3) 한 프레임의 GT 사람들, pred (m, 14, 3) 예측들.
    GT-예측 평균 관절거리 행렬에서 가장 가까운 쌍부터 greedy 로 1:1 배정, 남는 예측은 벌점 없음
    -> 예측을 많이 낼수록 유리하다 (공식 PETR 은 100개). 배정 못 받은 GT 는 pred[-1] 로 잰다 (원 코드 동작).
    원 코드의 임계값 50 은 미터라 사실상 무한대다 -> 여기선 생략.
    """
    real = np.asarray(real, np.float64)
    pred = np.asarray(pred, np.float64)
    d = np.linalg.norm(real[:, None] - pred[None], axis=-1).mean(-1)            # (n, m)
    corres = -np.ones(len(real), int)
    used = np.zeros(len(pred), bool)
    for flat in np.argsort(d, axis=None, kind='stable'):
        i, j = divmod(int(flat), d.shape[1])
        if corres[i] < 0 and not used[j]:
            corres[i], used[j] = j, True
    return float(np.linalg.norm(real - pred[corres], axis=-1).mean())


def parse_persons(s):
    """'1' -> (1,), '12' -> (1, 2), '123' -> (1, 2, 3)"""
    p = tuple(sorted({int(c) for c in str(s)}))
    if not p or any(c not in (1, 2, 3) for c in p):
        raise ValueError(f"persons 는 1·2·3 의 조합 (받은 값 {s!r})")
    return p


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=None, help='기본은 config.PIW3D_ROOT')
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--split', default='official', choices=SPLITS)
    ap.add_argument('--persons', default='123')
    args = ap.parse_args()

    if args.root is None:
        from wifihpe import config as cfg
        args.root = cfg.PIW3D_ROOT

    if args.build_cache:
        build_cache(args.root, workers=args.workers)
        raise SystemExit(0)

    persons = parse_persons(args.persons)
    sp = make_split(args.root, args.split, persons)
    for part in ('train', 'val'):
        ds = PiW3DDataset(args.root, sp[part], num_persons=max(persons), name=f'piw3d/{args.split}/{part}')
        print(ds.describe())
    csi, kp, tgt, label, weight, sid = ds[0]
    print(f"샘플 0: csi {tuple(csi.shape)}, kp {tuple(kp.shape)}, label {label}, weight {weight}")
