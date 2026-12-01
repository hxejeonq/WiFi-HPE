"""Person-in-WiFi 3D 어댑터의 데이터 없이 도는 부분.

    python -m tests.test_piw3d
"""

import numpy as np

from wifihpe.data import piw3d

fails = []


def check(name, ok):
    print(f"  {'ok ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


rng = np.random.default_rng(0)


def rand_csi():
    return rng.normal(size=piw3d.RAW_SHAPE) + 1j * rng.normal(size=piw3d.RAW_SHAPE)


print("이름·인원 파싱")
check("S23_04_120 -> (2, 3, 4, 120)", piw3d.parse_name('S23_04_120') == (2, 3, 4, 120))
check("잘못된 이름은 ValueError", raises(piw3d.parse_name, 'E01_S01'))
check("'321' -> (1, 2, 3)", piw3d.parse_persons('321') == (1, 2, 3))
check("'4' 는 ValueError", raises(piw3d.parse_persons, '4'))

print("CSI 특징")
amp = piw3d.csi_features(rand_csi())
check("모양 amp (9,20,30)", amp.shape == (9, 20, 30))
check("진폭 min-max [0, 1]", amp.min() >= 0 and amp.max() <= 1)

c = rand_csi()
off = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(3, 1, 1, 20)))          # 수신기·패킷마다 공통 위상 (CFO 같은)
check("공통 위상에 진폭 불변", np.allclose(piw3d.csi_features(c), piw3d.csi_features(c * off), atol=1e-5))

print("공식 평가 (greedy, 남는 예측 무벌점)")
real = rng.normal(size=(2, 14, 3)) * 100
check("예측 = GT 이면 0", piw3d.official_mpjpe(real, real) < 1e-9)
check("GT 순서와 무관", abs(piw3d.official_mpjpe(real, real[::-1])) < 1e-9)
far = real + 5000
check("남는 예측(먼 것)은 벌점 없음", piw3d.official_mpjpe(real, np.concatenate([real, far])) < 1e-9)
one = piw3d.official_mpjpe(real, real[:1])
check("배정 못 받은 GT 는 pred[-1] 로 잰다 (원 코드 동작)",
      abs(one - np.linalg.norm(real - real[[0, 0]], axis=-1).mean()) < 1e-9)

print("FAIL" if fails else "전부 통과")
raise SystemExit(1 if fails else 0)
