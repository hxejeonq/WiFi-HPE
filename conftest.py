"""pytest 로 돌릴 때 wifihpe 패키지와 scripts/ 를 찾게 해준다.

tests/ 는 -m 으로 실행하면 cwd 가 sys.path 에 들어가서 문제가 없지만,
`pytest tests/` 로 다른 디렉토리에서 부르면 그렇지 않다. 이 파일이 있는 위치가
곧 실행 루트이므로 여기서 한 번만 잡아준다.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
