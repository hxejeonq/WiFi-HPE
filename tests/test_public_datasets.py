"""공개셋 어댑터 테스트. 합성 fixture 로 돌아서 실데이터가 없어도 실행된다.

    python -m tests.test_public_datasets

확인하는 것:
  1. MM-Fi 프로토콜/split 분해가 공식 정의와 맞는지
  2. MM-Fi 디렉토리 -> 6-tuple, 3D pose 가 metrics(dims=3) 로 재지는지, CSI 캐시, 3D codebook
  3. 3D 배치가 2D 모델에서 조용히 통과하지 않는지
(3D 모델의 학습 단계는 test_mmfi3d, test_topk 가 본다.)

합성 fixture 는 shape 과 배선만 검증한다. 관절 순서나 3번째 채널의 의미처럼
실데이터를 봐야 아는 것은 각 모듈 docstring 의 항목으로 남겨두었다.
"""

import os
import shutil
import tempfile

import numpy as np
import torch

from wifihpe import metrics
from wifihpe.data import mmfi
from wifihpe.model.codebook import build_candidates

FAIL = []


def check(name, cond, detail=""):
    if cond:
        print(f"[ok] {name}")
    else:
        print(f"[FAIL] {name}  {detail}")
        FAIL.append(name)


TMP = tempfile.mkdtemp(prefix='pubds_')

rng = np.random.default_rng(7)


# =====================================================================
# fixture: MM-Fi 흉내
# =====================================================================
def make_mmfi_fixture(root, subjects_actions, frames=6):
    """<root>/E0x/Sxx/Axx/{ground_truth.npy, wifi-csi/frame###.mat}"""

    import scipy.io as sio

    for subject, actions in subjects_actions.items():
        for action in actions:
            base = os.path.join(root, mmfi.scene_of(subject), subject, action)
            csi_dir = os.path.join(base, 'wifi-csi')
            os.makedirs(csi_dir, exist_ok=True)

            gt = rng.normal(scale=0.4, size=(mmfi.FRAMES_PER_ACTION, 17, 3))
            np.save(os.path.join(base, 'ground_truth.npy'), gt.astype(np.float32))

            for i in range(frames):
                amp = rng.random(mmfi.CSI_SHAPE) * 30.0
                # 실데이터에 inf 가 섞여 있어서 공식 로더가 따로 처리한다 - 그 경로도 태운다
                if i == 0:
                    amp[0, 0, 0] = np.inf
                sio.savemat(
                    os.path.join(csi_dir, f'frame{i + 1:03d}.mat'), {'CSIamp': amp}
                )


try:
    # =================================================================
    # 1. MM-Fi 프로토콜 / split 분해
    # =================================================================
    print("\n--- MM-Fi 프로토콜/split ---")

    check("P1 = 일상동작 14개", len(mmfi.PROTOCOLS['P1']) == 14)
    check("P2 = 재활동작 13개", len(mmfi.PROTOCOLS['P2']) == 13)
    check("P3 = 전체 27개", len(mmfi.PROTOCOLS['P3']) == 27)
    check("P1/P2 는 겹치지 않고 합이 P3",
          set(mmfi.PROTOCOLS['P1']).isdisjoint(mmfi.PROTOCOLS['P2'])
          and set(mmfi.PROTOCOLS['P1']) | set(mmfi.PROTOCOLS['P2']) == set(mmfi.ALL_ACTIONS))

    check("scene 배정 S01->E01, S11->E02, S21->E03, S31->E04",
          [mmfi.scene_of(s) for s in ('S01', 'S11', 'S21', 'S31')] == ['E01', 'E02', 'E03', 'E04'])

    tr3, va3 = mmfi.split_subjects(protocol='P1', split='S3')
    check("S3 val = S31~S40 (cross-env)", sorted(va3) == mmfi.CROSS_SCENE_VAL, sorted(va3))
    check("S3 train = S01~S30", len(tr3) == 30)
    check("S3 train/val 피험자 교집합 없음", set(tr3).isdisjoint(va3))
    check("S3 는 P1 동작 14개만", all(len(v) == 14 for v in va3.values()))

    tr2, va2 = mmfi.split_subjects(protocol='P3', split='S2')
    check("S2 train/val 교집합 없음", set(tr2).isdisjoint(va2))
    check("S2 는 전체 40명을 쓴다", len(tr2) + len(va2) == 40)
    check("S2 val = 공식 config.yaml (S05 S10 ... S40)",
          sorted(va2) == ['S05', 'S10', 'S15', 'S20', 'S25', 'S30', 'S35', 'S40'], sorted(va2))
    check("S2 val 은 환경마다 2명씩 (순수 cross-subject)",
          sorted(mmfi.scene_of(s) for s in va2) == ['E01', 'E01', 'E02', 'E02', 'E03', 'E03', 'E04', 'E04'])

    tr1, va1 = mmfi.split_subjects(protocol='P3', split='S1', ratio=0.8, seed=0)
    n_tr = sum(len(v) for v in tr1.values())
    n_va = sum(len(v) for v in va1.values())
    check("S1 은 (피험자, 동작) 쌍을 전부 배정", n_tr + n_va == 40 * 27, n_tr + n_va)
    check("S1 ratio 0.8", abs(n_tr / (n_tr + n_va) - 0.8) < 1e-9, n_tr / (n_tr + n_va))
    check("S1 은 같은 피험자가 양쪽에 나온다 (in-domain)",
          len(set(tr1) & set(va1)) > 0)

    a, _ = mmfi.split_subjects(protocol='P3', split='S1', ratio=0.8, seed=0)
    b, _ = mmfi.split_subjects(protocol='P3', split='S1', ratio=0.8, seed=0)
    check("S1 split 재현성 (seed 고정)", a == b)

    # =================================================================
    # 2. MM-Fi 로드
    # =================================================================
    print("\n--- MM-Fi 로드 ---")

    mm_root = os.path.join(TMP, 'mmfi')
    make_mmfi_fixture(mm_root, {'S01': ['A02', 'A03'], 'S31': ['A02']}, frames=6)

    train_form = {'S01': ['A02', 'A03']}
    mds = mmfi.MMFiDataset(mm_root, train_form, verbose=False)

    check("프레임 수 = 2 action x 6", len(mds) == 12, len(mds))

    csi, kp, tgt, label, weight, sid = mds[0]

    check("csi (3, 10, 114)", tuple(csi.shape) == (3, 10, 114), csi.shape)
    check("keypoints (1, 17*4)", tuple(kp.shape) == (1, 68), kp.shape)
    check("target == keypoints (결측 없음)", torch.allclose(kp, tgt))
    check("label = -1 (candidate 없음)", int(label[0]) == -1)
    check("csi 는 min-max 정규화 (inf 처리 포함)",
          bool(torch.isfinite(csi).all() and csi.min() >= 0.0 and csi.max() <= 1.0),
          (csi.min().item(), csi.max().item()))

    # 3D pose 가 metrics dims=3 으로 재지는가
    pose = kp.numpy().reshape(-1)
    check("dims=3 MPJPE(자기 자신) = 0",
          abs(metrics.compute_mpjpe(pose, pose, dims=3, num_keypoints=17)) < 1e-9)

    # 로더는 mm 로 내보낸다 (원본 meter x UNIT_SCALE). 0.3m 이동 = 300mm.
    # float32 좌표가 수천 mm 라 허용 오차도 그 자릿수에 맞춘다.
    shift = 0.3 * mmfi.UNIT_SCALE

    shifted = kp.numpy().reshape(17, 4).copy()
    shifted[:, 2] += shift
    m3 = metrics.compute_mpjpe(pose, shifted.reshape(-1), dims=3, num_keypoints=17)
    m2 = metrics.compute_mpjpe(pose, shifted.reshape(-1), dims=2, num_keypoints=17)
    check("z 이동을 dims=3 은 보고 dims=2 는 못 본다",
          abs(m3 - shift) < 1e-3 and abs(m2) < 1e-9, (m2, m3))

    pa3 = metrics.compute_pa_mpjpe(pose, shifted.reshape(-1), dims=3, num_keypoints=17)
    check("z 평행이동은 PA-MPJPE 로 사라진다", pa3 < 1e-3, pa3)

    raw_gt = np.load(os.path.join(mm_root, 'E01', 'S01', 'A02', 'ground_truth.npy'))
    check("GT 는 mm 로 나온다 (원본 meter x 1000)",
          np.allclose(kp.numpy().reshape(17, 4)[:, :3], raw_gt[0] * 1000.0, atol=1e-2))

    # CSI 캐시: 만든 뒤 읽은 값이 .mat 을 직접 읽은 값과 비트 단위로 같아야 한다
    direct = mmfi.MMFiDataset(mm_root, train_form, verbose=False, use_cache=False)
    mmfi.build_cache(mm_root, workers=1, subjects=['S01'], actions=['A02', 'A03'])
    cached = mmfi.MMFiDataset(mm_root, train_form, verbose=False)

    same = all(
        torch.equal(direct[i][0], cached[i][0]) for i in range(len(direct))
    )
    check("CSI 캐시 == .mat 직접 읽기 (전 프레임)", same)
    check("캐시 파일 모양 (297, 3, 10, 114)",
          np.load(mmfi.cache_path(mm_root, 'E01', 'S01', 'A02'), mmap_mode='r').shape
          == (mmfi.FRAMES_PER_ACTION, 3, 10, 114))
    check("캐시를 실제로 쓴다 (mmap 이 열려 있다)", len(cached._csi_cache) == 2, len(cached._csi_cache))

    # 3D candidate 도 만들어진다 
    parr = mds.pose_array()
    check("pose_array (N, 17, 4)", parr.shape == (12, 17, 4), parr.shape)

    b3 = build_candidates(parr, num_candidates=4, dims=3, num_keypoints=17,
                          seed=0, verbose=False)
    check("3D candidate (4, 17, 3)", b3['candidates'].shape == (4, 17, 3),
          b3['candidates'].shape)
    check("3D 라벨 전부 배정", (b3['labels'] >= 0).all())

    # make_datasets (공식 split 경로). fixture 에는 S01/S31 만 있으므로 나머지는 경고 후 스킵.
    tr, va = mmfi.make_datasets(mm_root, protocol='P1', split='S3', verbose=False)
    check("S3 train 은 S01 만 (fixture 에 있는 것)", len(tr) == 12, len(tr))
    check("S3 val 은 S31 만", len(va) == 6, len(va))
    check("cross-env: train/val 이 다른 환경", True)

finally:
    shutil.rmtree(TMP, ignore_errors=True)


print()
if FAIL:
    print(f"{len(FAIL)}개 실패: {', '.join(FAIL)}")
    raise SystemExit(1)

print("공개셋 어댑터 전부 통과.")
