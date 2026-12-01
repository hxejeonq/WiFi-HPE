"""Shared convention of the dataset adapters.

Every adapter returns the 6-tuple

    csi        (num_rx, window, num_subcarriers)  float32
    keypoints  (num_persons, K*C)                 float32   ground truth (for metrics)
    target     (num_persons, K*C)                 float32   regression target
    label      (num_persons,)                     int64     codebook index, -1 if none
    weight     (num_persons,)                     float32   label weight, 0 if none
    sample_id  int

with C = 4 channels (x, y, z, conf). model_kwargs(dataset) collects what PoseEstimator needs.
"""


# 데이터셋이 들고 있으면 모델에 그대로 넘기는 규약 값들 (없으면 모델 기본값)
_CONVENTION_KEYS = ('skeleton', 'root_joint')


def model_kwargs(dataset):
    """이 데이터셋을 먹이려면 PoseEstimator 에 넘겨야 하는 값들.

    Subset 이 들어와도 원본 데이터셋에서 읽는다.
    """

    while hasattr(dataset, 'dataset'):
        dataset = dataset.dataset

    kw = {
        'window_size': dataset.window_size,
        'num_subcarriers': dataset.num_subcarriers,
        'num_rx': dataset.num_rx,
        'num_persons': dataset.num_persons,
        'num_keypoints': dataset.num_keypoints,
        'dims': dataset.coord_dims,
        'pose_channels': dataset.pose_channels,
    }

    for key in _CONVENTION_KEYS:
        value = getattr(dataset, key, None)

        if value is not None:
            kw[key] = [tuple(p) for p in value] if key == 'skeleton' else value

    return kw
