"""MM-Fi (ybhbingo/MMFi_dataset) 어댑터. 주 벤치마크.

    데이터: https://github.com/ybhbingo/MMFi_dataset  (NeurIPS 2023 D&B)

디렉토리:

    <MMFI_ROOT>/E0{1..4}/S{01..40}/A{01..27}/
        ground_truth.npy          (297, 17, 3)  3D xyz (meter)
        wifi-csi/frame001.mat ...  각 (3, 114, 10) = 3안테나 x 114subcarrier x 10패킷
                                   키는 'CSIamp' (amplitude - amp-only 인 우리에게 딱 맞다)

우리 규약으로는 프레임 하나가 샘플 하나이고 csi (R=3, T=10, S=114) 가 된다.

프로토콜 / split (공식 정의)
---------------------------
프로토콜은 동작 부분집합이다:
    P1  일상동작 14개    A02 A03 A04 A05 A13 A14 A17 A18 A19 A20 A21 A22 A23 A27
    P2  재활동작 13개    A01 A06 A07 A08 A09 A10 A11 A12 A15 A16 A24 A25 A26
    P3  전체 27개

split 은 피험자 배정이다:
    S1  random        동작마다 피험자를 섞어 ratio 만큼 train (in-domain)
    S2  cross-subject 환경마다 5·10번째 피험자(8명) val / 나머지 32명 train
    S3  cross-scene   S01~S30 (E01~E03) train / S31~S40 (E04) val  <- cross-env

의 baseline 수치가 전부 이 조합으로 리포트돼 있다
(DT-Pose MMFi S1 165.3 / P1-S3 332.7, C-MambaPose P1-S3 298.5, RePos P3-S3 296.1).

S2 의 val 피험자는 공식 toolbox 의 config.yaml 값이다:
   https://github.com/ybhbingo/MMFi_dataset/blob/main/config.yaml
   S05 S10 S15 S20 S25 S30 S35 S40 - 환경(E01~E04)마다 2명씩이라 S2 는 순수한
   cross-subject 가 된다. S1/S3 도 공식 정의 그대로다.

S1 비율은 toolbox(0.8)를 따른다. 논문 본문은 "3:1" 로 적었다 - 원저자 쪽
   불일치이므로 표에는 "toolbox config 기준" 이라고 명시할 것.

GT 규약 (실데이터 1/10 표본으로 판정)
----------------------------------------------------------------------
    관절 순서  H36M 17 (0 pelvis = 양 hip 중점, 1-3 R 다리, 4-6 L 다리, 7 spine,
               8 thorax, 9 neck/nose, 10 head, 11-13 L 팔, 14-16 R 팔)
    단위       원본은 meter. 로더가 mm 로 바꿔서 내보낸다 (UNIT_SCALE).
               모델 손실 하이퍼파라미터(pos_beta 등)가 픽셀 자릿수에 맞춰져 있어서
               미터 그대로면 위치 손실이 사실상 0 이 된다. 논문들도 mm 로 보고한다.
    좌표계     카메라 좌표, y 가 아래, z = 깊이 (2.5~3.7m)

CSI 캐시
--------
.mat 하나를 scipy 로 여는 데 ~4.5ms 라 (초당 ~220 프레임) 32만 프레임을 한 번 훑는 데
24분이 걸린다. 매 epoch 이 비용을 내지 않도록 전처리를 끝낸 CSI 를 시퀀스별
.npy 로 한 번만 만들어 둔다 (전체 ~4.4GB):

    python -m wifihpe.data.mmfi --build-cache [--workers 12]

    <root>/_cache/<CSI_CACHE_VERSION>/E01_S01_A01.npy   (297, 3, 10, 114) float32
                                                        결손 프레임은 NaN

캐시가 있으면 로더가 자동으로 쓰고(mmap), 없으면 .mat 을 직접 읽는다.
_read_csi 의 전처리를 바꾸면 CSI_CACHE_VERSION 을 올릴 것.

평가 규약: 공식 toolbox 의 MPJPE 는 root 정렬 없는 절대 좌표 오차다
(mmfi_lib/evaluate.py calulate_error). 그래서 모델 출력도 절대 좌표여야 하고,
root-relative 는 codebook 안에서만 쓴다 (PoseEstimator(root_joint=0)).
"""

import os

import numpy as np
import torch
from torch.utils.data import Dataset


NUM_KEYPOINTS = 17
FRAMES_PER_ACTION = 297

# 원본 meter -> 로더 출력 mm
UNIT_SCALE = 1000.0
UNIT = 'mm'

ROOT_JOINT = 0          # pelvis

# H36M 17 뼈대. config.SKELETON_PAIRS 는 COCO18 인덱스라 여기에 쓰면 틀린 뼈가 된다.
H36M_PAIRS = [
    (0, 1), (1, 2), (2, 3),           # R 다리
    (0, 4), (4, 5), (5, 6),           # L 다리
    (0, 7), (7, 8), (8, 9), (9, 10),  # 몸통-머리
    (8, 11), (11, 12), (12, 13),      # L 팔
    (8, 14), (14, 15), (15, 16),      # R 팔
]

# nPCK 정규화 길이 = RShoulder ~ LHip (config.PCK_NORM_PAIR 와 같은 정의, H36M 인덱스)
PCK_NORM_PAIR = (14, 4)

# 몸통 길이 하한 (mm). 픽셀용 10 을 그대로 쓰면 1cm 라 사실상 하한이 없다.
# RShoulder~LHip 실측은 ~0.5m 이므로 50mm 아래는 GT 오류로 본다.
TORSO_MIN = 50.0

CSI_SHAPE = (3, 114, 10)          # (antenna, subcarrier, packet) - 원본 'CSIamp'

ALL_SUBJECTS = [f'S{i:02d}' for i in range(1, 41)]
ALL_ACTIONS = [f'A{i:02d}' for i in range(1, 28)]

PROTOCOLS = {
    'P1': ['A02', 'A03', 'A04', 'A05', 'A13', 'A14', 'A17',
           'A18', 'A19', 'A20', 'A21', 'A22', 'A23', 'A27'],
    'P2': ['A01', 'A06', 'A07', 'A08', 'A09', 'A10', 'A11',
           'A12', 'A15', 'A16', 'A24', 'A25', 'A26'],
    'P3': list(ALL_ACTIONS),
}

# S3 cross-scene: E04(S31~S40) 를 val 로 뺀다. 공식 정의.
CROSS_SCENE_VAL = [f'S{i:02d}' for i in range(31, 41)]

# S2 cross-subject: 공식 config.yaml 의 val 피험자 (환경마다 5·10번째).
CROSS_SUBJECT_VAL = [f'S{i:02d}' for i in range(5, 41, 5)]

CSI_CACHE_VERSION = 'csiamp_minmax_v1'

# S1 random split 기본값 (공식 예제와 동일한 형태: 동작마다 seed 를 1씩 올린다)
RANDOM_SPLIT_RATIO = 0.8
RANDOM_SPLIT_SEED = 0


def scene_of(subject):
    """피험자 -> 환경. S01~S10=E01, S11~S20=E02, S21~S30=E03, S31~S40=E04."""

    n = int(subject[1:])

    if not 1 <= n <= 40:
        raise ValueError(f"MM-Fi 에 없는 피험자다: {subject}")

    return f'E{(n - 1) // 10 + 1:02d}'


def split_subjects(protocol='P3', split='S1', ratio=None, seed=None,
                   cross_subject_val=None):
    """-> (train_form, val_form). 각각 {subject: [action, ...]}

    공식 MMFi_dataset 의 decode_config 와 같은 규칙이다.
    """

    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol!r} ({', '.join(PROTOCOLS)})")

    if split not in ('S1', 'S2', 'S3'):
        raise ValueError(f"unknown split: {split!r} (S1|S2|S3)")

    actions = PROTOCOLS[protocol]

    train_form, val_form = {}, {}

    if split == 'S1':
        # 동작마다 피험자를 다시 섞는다 (공식 구현 그대로 - seed 를 1씩 올린다)
        rs = RANDOM_SPLIT_SEED if seed is None else seed
        r = RANDOM_SPLIT_RATIO if ratio is None else ratio

        pool = ALL_SUBJECTS

        for action in actions:
            rng = np.random.RandomState(rs)
            idx = rng.permutation(len(pool))

            cut = int(np.floor(r * len(pool)))

            for i in idx[:cut]:
                train_form.setdefault(pool[i], []).append(action)

            for i in idx[cut:]:
                val_form.setdefault(pool[i], []).append(action)

            rs += 1

    else:
        val_subjects = (
            CROSS_SCENE_VAL if split == 'S3'
            else (cross_subject_val or CROSS_SUBJECT_VAL)
        )

        for s in ALL_SUBJECTS:
            (val_form if s in val_subjects else train_form)[s] = list(actions)

    return train_form, val_form


def calib_split(train_form, frac, seed=100):
    """train_form -> (train_form, calib_form). temperature 를 맞출 보정셋을 train 에서 뗀다.

    MM-Fi 에는 test 가 따로 없고 공식 val 은 checkpoint 선택에 쓰인다. 같은 셋에서 T 를
    고르면 낙관적이므로(P1-S1 에서 T=11 이 나왔다), 학습에 안 쓴 녹화로 T 를 고른다.
    동작마다 그 동작을 가진 피험자 중 frac 비율을 뗀다 (= 피험자×동작 시퀀스 단위).
    """

    if not 0 < frac < 1:
        raise ValueError(f"frac 은 (0, 1) 이다 (받은 값 {frac!r})")

    by_action = {}
    for subj, actions in sorted(train_form.items()):
        for a in actions:
            by_action.setdefault(a, []).append(subj)

    train, calib = {}, {}
    rs = seed

    for a in sorted(by_action):
        subjects = by_action[a]
        idx = np.random.RandomState(rs).permutation(len(subjects))
        n_cal = max(1, int(round(frac * len(subjects))))

        for j, i in enumerate(idx):
            (calib if j < n_cal else train).setdefault(subjects[i], []).append(a)

        rs += 1

    return train, calib


def _read_csi(path):
    """frame###.mat -> (3, 114, 10) float32 amplitude.

    공식 로더와 같은 전처리: inf -> NaN -> 그 열의 평균으로 대체, 그 뒤 min-max 정규화.
    """

    import scipy.io as sio

    data = sio.loadmat(path)['CSIamp'].astype(np.float64)

    data[np.isinf(data)] = np.nan

    if np.isnan(data).any():
        # 패킷 축을 따라가며 NaN 을 그 슬라이스의 평균으로 채운다 (공식 구현과 동일)
        for i in range(data.shape[-1]):
            sl = data[:, :, i]
            if np.isnan(sl).any():
                m = np.nanmean(sl)
                sl[np.isnan(sl)] = 0.0 if np.isnan(m) else m

    lo, hi = np.min(data), np.max(data)

    if hi > lo:
        data = (data - lo) / (hi - lo)

    return data.astype(np.float32)


def cache_dir(root):
    return os.path.join(root, '_cache', CSI_CACHE_VERSION)


def cache_path(root, scene, subject, action):
    return os.path.join(cache_dir(root), f'{scene}_{subject}_{action}.npy')


def _build_sequence_cache(args):
    """시퀀스 하나 -> (297, R, T, S) .npy. 이미 있으면 건너뛴다. -> (path, 만든 프레임 수)"""

    root, scene, subject, action = args

    out = cache_path(root, scene, subject, action)

    if os.path.exists(out):
        return out, 0

    csi_dir = os.path.join(root, scene, subject, action, 'wifi-csi')

    r, s, t = CSI_SHAPE
    arr = np.full((FRAMES_PER_ACTION, r, t, s), np.nan, dtype=np.float32)

    n = 0

    for i in range(FRAMES_PER_ACTION):
        path = os.path.join(csi_dir, f'frame{i + 1:03d}.mat')

        # 로더와 같은 규칙으로 결손 프레임을 건너뛴다 (그 자리는 NaN 으로 남는다)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue

        arr[i] = _read_csi(path).transpose(0, 2, 1)
        n += 1

    # 반쯤 쓰다 죽은 파일이 캐시로 쓰이지 않게 임시 이름으로 쓰고 바꾼다
    tmp = out[:-4] + '.tmp.npy'
    np.save(tmp, arr)
    os.replace(tmp, out)

    return out, n


def build_cache(root, workers=8, subjects=None, actions=None):
    """전체(또는 일부) 시퀀스의 CSI 캐시를 만든다."""

    from concurrent.futures import ProcessPoolExecutor

    os.makedirs(cache_dir(root), exist_ok=True)

    jobs = [
        (root, scene_of(sub), sub, act)
        for sub in (subjects or ALL_SUBJECTS)
        for act in (actions or ALL_ACTIONS)
        if os.path.isdir(os.path.join(root, scene_of(sub), sub, act, 'wifi-csi'))
    ]

    print(f"[cache] {len(jobs)} 시퀀스 -> {cache_dir(root)} (workers={workers})")

    done = made = 0

    def report(n):
        nonlocal done, made
        done += 1
        made += n

        if done % 50 == 0 or done == len(jobs):
            print(f"  {done}/{len(jobs)} 시퀀스 (새로 읽은 프레임 {made})", flush=True)

    # workers<=1 이면 프로세스를 띄우지 않는다. Windows 는 spawn 이라 __main__ 가드 없는
    # 스크립트(tests/*) 에서 프로세스 풀을 열면 자식이 그 스크립트를 다시 실행하다 죽는다.
    if workers <= 1:
        for job in jobs:
            report(_build_sequence_cache(job)[1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for _, n in ex.map(_build_sequence_cache, jobs, chunksize=4):
                report(n)

    return len(jobs)


class MMFiDataset(Dataset):
    """MM-Fi wifi-csi -> 6-tuple 규약 (wifihpe/data/base.py).

        csi        (3, 10, 114)  = (안테나, 패킷=시간, subcarrier)
        keypoints  (1, 17*4)     = (x, y, z, conf) x 17
        target     (1, 17*4)
        label      (1,)  int64   candidate 없으면 -1
        weight     (1,)  float32
        sample_id  int

    프레임이 32만 개라 전부 메모리에 올리지 않는다. 인덱스만 만들고 __getitem__ 에서
    읽는다 (preload=True 로 소량은 미리 올릴 수 있다 - shape 확인용).
    """

    coord_dims = 3
    num_keypoints = NUM_KEYPOINTS
    num_persons = 1

    # 모델/평가가 데이터셋에서 읽어가는 규약 (scripts.train 이 PoseEstimator 에 넘긴다)
    skeleton = H36M_PAIRS
    pck_pair = PCK_NORM_PAIR
    torso_min = TORSO_MIN
    root_joint = ROOT_JOINT
    unit = UNIT

    def __init__(self, root, data_form, name='mmfi', limit=None,
                 labels=None, n_valid=None, preload=False, verbose=True,
                 require_csi=True, unit_scale=UNIT_SCALE, use_cache=True):

        self.root = root
        self.name = name
        self.unit_scale = float(unit_scale)
        self.use_cache = use_cache
        self._csi_cache = {}      # cache 경로 -> mmap 배열 (worker 마다 따로 연다)

        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"MM-Fi 루트가 없다: {root}\n"
                f"  기대하는 구조: <root>/E01/S01/A01/{{ground_truth.npy, wifi-csi/frame001.mat}}\n"
                f"  https://github.com/ybhbingo/MMFi_dataset"
            )

        self.items = []          # (csi_path, gt_path, frame_idx, cache_path)
        self._gt_cache = {}

        missing = []

        for subject in sorted(data_form):
            for action in sorted(data_form[subject]):

                base = os.path.join(root, scene_of(subject), subject, action)
                gt_path = os.path.join(base, 'ground_truth.npy')
                csi_dir = os.path.join(base, 'wifi-csi')

                if not os.path.exists(gt_path):
                    missing.append(base)
                    continue

                if require_csi and not os.path.isdir(csi_dir):
                    missing.append(csi_dir)
                    continue

                for i in range(FRAMES_PER_ACTION):
                    csi_path = os.path.join(csi_dir, f'frame{i + 1:03d}.mat')

                    # 공식 로더도 빈 파일을 건너뛴다 (일부 프레임이 결손이다)
                    if require_csi:
                        if not os.path.exists(csi_path):
                            continue
                        if os.path.getsize(csi_path) == 0:
                            continue

                    self.items.append((
                        csi_path, gt_path, i,
                        cache_path(root, scene_of(subject), subject, action),
                    ))

                    if limit and len(self.items) >= limit:
                        break

                if limit and len(self.items) >= limit:
                    break

            if limit and len(self.items) >= limit:
                break

        if missing and verbose:
            print(
                f"  [warn] {len(missing)}개 경로가 없어 건너뛴다 "
                f"(예: {missing[0]})"
            )

        if not self.items:
            raise FileNotFoundError(
                f"{root} 에서 읽을 프레임이 하나도 없다. "
                f"디렉토리 구조를 확인할 것."
            )

        n = len(self.items)

        # segment_split 이 쓰는 속성. MM-Fi 는 프레임 하나가 샘플 하나라 창이
        # 겹치지 않는다 -> 시퀀스(피험자 x 동작) 하나를 녹화 하나 = 구간 하나로 본다.
        # 그러면 val 은 시퀀스 통째로 빠지고 버퍼도 생기지 않는다.
        seq_of = {}
        self.sample_recording = np.asarray(
            [seq_of.setdefault(it[1], len(seq_of)) for it in self.items], dtype=np.int32
        )
        self.sample_segment = self.sample_recording.copy()
        self.sample_window_idx = np.asarray([it[2] for it in self.items], dtype=np.int64)

        # 샘플별 피험자 번호 (S07 -> 7). 피험자 적대 학습의 타겟 (scripts.train --adv-weight)
        self.sample_subject = np.asarray(
            [int(os.path.basename(os.path.dirname(os.path.dirname(it[1])))[1:]) for it in self.items],
            dtype=np.int64,
        )

        self.labels = (
            np.full((n, 1), -1, dtype=np.int64) if labels is None
            else np.asarray(labels, dtype=np.int64).reshape(n, 1)
        )

        self.weights = np.where(
            self.labels >= 0,
            1.0 if n_valid is None else np.asarray(n_valid).reshape(n, 1) / NUM_KEYPOINTS,
            0.0,
        ).astype(np.float32)

        # 모델/지표 쪽에서 참조하는 shape 정보
        self.num_rx, self.num_subcarriers, self.window_size = (
            CSI_SHAPE[0], CSI_SHAPE[1], CSI_SHAPE[2]
        )
        self.pose_channels = self.coord_dims + 1
        self.pose_dim = NUM_KEYPOINTS * self.pose_channels

        self.preloaded = None

        if preload:
            self.preloaded = np.stack([self._csi(i) for i in range(n)])

        n_cached = len({it[3] for it in self.items if os.path.exists(it[3])}) if use_cache else 0
        n_seq = len(seq_of)

        if verbose and use_cache and n_cached < n_seq:
            print(
                f"  [cache] {n_seq} 시퀀스 중 {n_cached} 개만 CSI 캐시가 있다 - 나머지는 .mat 을 "
                f"직접 읽어 느리다 (python -m wifihpe.data.mmfi --build-cache)"
            )

        if verbose:
            print(
                f"[mmfi] {name}: {n} frames "
                f"({len(data_form)} subjects), csi {CSI_SHAPE} -> "
                f"({self.num_rx}, {self.window_size}, {self.num_subcarriers}), "
                f"pose {NUM_KEYPOINTS}x{self.pose_channels}"
            )

    # ------------------------------------------------------------------

    def _gt(self, path):
        if path not in self._gt_cache:
            arr = np.load(path)

            if arr.shape[1:] != (NUM_KEYPOINTS, 3):
                raise ValueError(
                    f"{path} 의 GT shape 가 예상과 다르다: {arr.shape} "
                    f"(기대 (*, {NUM_KEYPOINTS}, 3))"
                )

            self._gt_cache[path] = (arr * self.unit_scale).astype(np.float32)

        return self._gt_cache[path]

    def _csi(self, idx):
        """-> (R=3, T=10, S=114)"""

        return self._csi_amp(idx)

    def _csi_amp(self, idx):
        """-> (R=3, T=10, S=114) 진폭 (min-max)"""

        csi_path, _, frame, cpath = self.items[idx]

        if self.use_cache:
            arr = self._csi_cache.get(cpath)

            if arr is None and os.path.exists(cpath):
                arr = np.load(cpath, mmap_mode='r')
                self._csi_cache[cpath] = arr

            if arr is not None:
                return np.array(arr[frame])

        raw = _read_csi(csi_path)                # (3, 114, 10)

        return raw.transpose(0, 2, 1)

    def describe(self):
        assigned = self.labels >= 0

        return (
            f"[{self.name}] {len(self)} frames\n"
            f"  csi        ({self.num_rx}, {self.window_size}, {self.num_subcarriers})"
            f"  <- 원본 CSIamp {CSI_SHAPE}\n"
            f"  keypoints  1 x {NUM_KEYPOINTS} x {self.pose_channels}ch "
            f"(x, y, z, conf) -> pose_dim {self.pose_dim}\n"
            f"  labels     {int(assigned.sum())}/{assigned.size} 배정\n"
            f"  규약       {self.unit if self.unit_scale == UNIT_SCALE else f'x{self.unit_scale:g} m'}"
            f" / H36M 17 / root J{ROOT_JOINT}"
        )

    def pose_array(self):
        """candidate 생성용 (N, 17, 4)."""
        return np.stack([self._pose(i) for i in range(len(self))])

    def _pose(self, idx):
        _, gt_path, frame, _ = self.items[idx]

        xyz = self._gt(gt_path)[frame]                    # (17, 3)

        conf = np.ones((NUM_KEYPOINTS, 1), dtype=np.float32)

        return np.concatenate([xyz, conf], axis=1)        # (17, 4)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        csi = (
            self.preloaded[idx] if self.preloaded is not None else self._csi(idx)
        )

        pose = self._pose(idx).reshape(1, self.pose_dim)

        return (
            torch.from_numpy(np.ascontiguousarray(csi)).float(),
            torch.from_numpy(pose).float(),
            torch.from_numpy(pose.copy()).float(),
            self.labels[idx].copy(),
            self.weights[idx].copy(),
            idx,
        )


def make_datasets(root, protocol='P3', split='S1', limit=None, preload=False,
                  verbose=True, **kwargs):
    """-> (train, val). 공식 프로토콜/split 정의를 그대로 쓴다."""

    train_form, val_form = split_subjects(protocol=protocol, split=split)

    if verbose:
        print(
            f"[mmfi] protocol={protocol} ({len(PROTOCOLS[protocol])} actions), "
            f"split={split} -> train {len(train_form)} / val {len(val_form)} subjects"
        )

    train = MMFiDataset(
        root, train_form, name=f'mmfi/{protocol}-{split}/train',
        limit=limit, preload=preload, verbose=verbose, **kwargs
    )
    val = MMFiDataset(
        root, val_form, name=f'mmfi/{protocol}-{split}/val',
        limit=limit, preload=preload, verbose=verbose, **kwargs
    )

    return train, val


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=None, help='기본은 config.MMFI_ROOT')
    ap.add_argument('--protocol', default='P3', choices=list(PROTOCOLS))
    ap.add_argument('--split', default='S1', choices=['S1', 'S2', 'S3'])
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--build-cache', action='store_true',
                    help='전처리된 CSI 를 시퀀스별 .npy 로 만든다 (한 번만)')
    ap.add_argument('--workers', type=int, default=8)

    args = ap.parse_args()

    if args.root is None:
        from wifihpe import config as cfg
        args.root = cfg.MMFI_ROOT

    if args.build_cache:
        build_cache(args.root, workers=args.workers)
        raise SystemExit(0)

    tr, va = make_datasets(
        args.root, protocol=args.protocol, split=args.split, limit=args.limit
    )

    print(tr.describe())
    print(va.describe())

    csi, kp, tgt, label, weight, sid = tr[0]
    print(
        f"\n샘플 0: csi {tuple(csi.shape)} {csi.dtype}, "
        f"keypoints {tuple(kp.shape)}, label {label}, weight {weight}"
    )
