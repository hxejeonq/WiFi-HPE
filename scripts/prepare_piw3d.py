"""Build the Person-in-WiFi 3D cache used by every PiW3D loader.

    python -m scripts.prepare_piw3d [--root <PIW3D_ROOT>] [--workers 8]
"""

import argparse

from wifihpe import config as cfg
from wifihpe.data.piw3d import build_cache

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=cfg.PIW3D_ROOT)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    build_cache(args.root, workers=args.workers)
