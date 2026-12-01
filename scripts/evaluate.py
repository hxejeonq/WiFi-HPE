"""Evaluate a trained checkpoint (MPJPE / PA-MPJPE / best-of-K / uncertainty).

    python -m scripts.evaluate --public mmfi --protocol P1 --split-mmfi S1 --name test
    python -m scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --name test
"""

from wifihpe.evaluate import main

if __name__ == '__main__':
    main()
