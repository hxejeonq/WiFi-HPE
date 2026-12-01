"""Score saved predictions with the proposed 1:1 protocol (Sec. 5).

    python -m scripts.evaluate_protocol --pred <pred_test.npz> --calib <pred_calib.npz>
"""

from wifihpe.protocol import main

if __name__ == '__main__':
    main()
