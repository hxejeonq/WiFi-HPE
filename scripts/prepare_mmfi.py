"""MM-Fi 원본 zip -> 필요한 것만 추출.

    python -m scripts.prepare_mmfi              # _download 의 zip 전부
    python -m scripts.prepare_mmfi --files E02 E03 E04
    python -m scripts.prepare_mmfi --dry-run    # 뭘 풀지만 보고 끝

왜 전체를 풀지 않는가
--------------------
E0x.zip 하나가 ~20GB 인데 그 중 대부분이 depth/lidar/mmwave 다. amp-only 연구에
필요한 것은 두 가지뿐이다:

    E0x/S##/A##/ground_truth.npy        3D GT (297, 17, 3)
    E0x/S##/A##/wifi-csi/frame###.mat   CSIamp (3, 114, 10)

이것만 풀면 zip 당 ~4GB 다 (E01 실측 4.4GB). depth 가 나중에 필요해지면 zip 이
`_download/` 에 그대로 남아 있으므로 다시 풀면 된다.

이어받기
-------
이미 있고 크기가 zip 안의 것과 같은 파일은 건너뛴다. 중간에 죽어도 다시 돌리면
남은 것부터 이어서 푼다. (크기 0 인 프레임이 원본에 실제로 존재하므로 "크기가
같으면 통과"는 그 파일도 정상 통과시킨다 - 로더가 알아서 건너뛴다.)
"""

import argparse
import os
import sys
import time
import zipfile

from wifihpe import config as cfg


def wanted(name):
    """이 zip 항목을 풀 것인가."""

    if name.endswith('/'):
        return False

    return name.endswith('ground_truth.npy') or '/wifi-csi/' in name


def extract_one(zip_path, dest_root, dry_run=False, report_every=30.0):
    """-> (푼 개수, 건너뛴 개수, 바이트)"""

    label = os.path.basename(zip_path)

    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist() if wanted(i.filename)]

        total = sum(i.file_size for i in members)

        print(f'  [{label}] 대상 {len(members)}개 / {total / 2**30:.2f} GiB',
              flush=True)

        if dry_run:
            for i in members[:3]:
                print(f'      예: {i.filename}')
            return 0, 0, 0

        done = skipped = written = 0
        t0 = last = time.time()

        for i, info in enumerate(members):
            out = os.path.join(dest_root, *info.filename.split('/'))

            # 이미 같은 크기로 있으면 건너뛴다 (재실행 시 이어서 풀기)
            if os.path.exists(out) and os.path.getsize(out) == info.file_size:
                skipped += 1
                continue

            os.makedirs(os.path.dirname(out), exist_ok=True)

            with z.open(info) as src, open(out, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
                    written += len(chunk)

            done += 1

            now = time.time()

            if now - last >= report_every:
                pct = 100 * (i + 1) / len(members)
                rate = written / (now - t0) / 2**20
                print(f'  [{label}] {i + 1}/{len(members)} ({pct:.1f}%)  '
                      f'{written / 2**30:.2f} GiB  {rate:.1f} MiB/s', flush=True)
                last = now

    print(f'  [{label}] 완료 - 푼 것 {done}, 건너뛴 것 {skipped}, '
          f'{written / 2**30:.2f} GiB', flush=True)

    return done, skipped, written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default=None,
                    help=f'zip 위치 (기본 {cfg.MMFI_ROOT}/_download)')
    ap.add_argument('--dest', default=None,
                    help=f'풀 위치 (기본 {cfg.MMFI_ROOT})')
    ap.add_argument('--files', nargs='+', default=None, metavar='E0x',
                    help='이것만 (기본: src 에 있는 zip 전부)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    src = args.src or os.path.join(cfg.MMFI_ROOT, '_download')
    dest = args.dest or cfg.MMFI_ROOT

    if not os.path.isdir(src):
        print(f'[mmfi-extract] zip 폴더가 없다: {src}')
        return 1

    names = args.files or sorted(
        os.path.splitext(f)[0] for f in os.listdir(src) if f.endswith('.zip')
    )

    print(f'[mmfi-extract] {src} -> {dest}')
    print(f'[mmfi-extract] 대상 {", ".join(names)}\n')

    missing = [n for n in names if not os.path.exists(os.path.join(src, f'{n}.zip'))]

    if missing:
        print(f'[mmfi-extract] zip 이 없다: {", ".join(missing)}')
        return 1

    os.makedirs(dest, exist_ok=True)

    grand = 0

    for name in names:
        _, _, written = extract_one(
            os.path.join(src, f'{name}.zip'), dest, dry_run=args.dry_run
        )
        grand += written

    print(f'\n[mmfi-extract] 전부 완료 ({grand / 2**30:.2f} GiB 새로 씀)')

    return 0


if __name__ == '__main__':
    sys.exit(main())
