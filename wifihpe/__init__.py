"""wifihpe: WiFi CSI 3D human pose estimation (library code).

    data/       MM-Fi and Person-in-WiFi 3D adapters
    model/      TCN encoder, codebook classification + residual regression, codebook construction
    metrics.py  MPJPE / PA-MPJPE
    protocol.py proposed 1:1 evaluation protocol (threshold on calibration split + Hungarian matching)
    evaluate.py checkpoint evaluation (CLI: python -m scripts.evaluate)

Entry points live in scripts/.
"""

import sys


def _tolerant_console():
    """콘솔이 못 그리는 글자 때문에 스크립트가 죽지 않게 한다.

    한국어 Windows 기본 콘솔은 cp949 라 일부 기호를 못 쓴다. 그대로 두면 print 한 줄이
    UnicodeEncodeError 를 내면서 계산이 다 끝난 뒤 출력 도중에 죽는다.

    인코딩은 건드리지 않고 오류 처리만 'replace' 로 바꾼다. cp949 를 유지하므로
    한글은 그대로 나오고, 못 그리는 기호만 '?' 가 된다.
    UTF-8 콘솔이면 애초에 해당 사항이 없다.

    파일로 리다이렉트했거나 pytest 가 stdout 을 가로챈 경우엔 reconfigure 가
    없을 수 있으므로 조용히 넘어간다.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.encoding and stream.errors != 'replace':
                stream.reconfigure(errors='replace')
        except (AttributeError, ValueError, OSError):
            pass


_tolerant_console()

# Windows: torchmetrics.text -> transformers -> sklearn -> pandas 체인 끝에서
# pyarrow 를 처음 로드하면 access violation 으로 프로세스가 죽는다.
# 다른 DLL 이 먼저 올라온 상태가 문제라, 패키지 import 시점에 한 번 먼저 불러 두면 안 죽는다.
try:
    import pyarrow  # noqa: F401
except ImportError:
    pass
