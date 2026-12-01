"""시간축 인코더 (WiFlow 의 TCN 을 이 파이프라인에 맞게 고친 것).

기존 PoseEstimator 의 시간 인코더는 flatten + Linear 였다:

    (B, T=151, 128) -> flatten(19328) -> Linear(19328, 512)

이 한 층이 파라미터 1,020만 개 중 990만 개(97%)를 차지하는데, 시간 불변성이 전혀 없다.
t=3 의 특징과 t=4 의 특징에 완전히 독립적인 가중치가 붙으므로, 같은 동작이 0.01초
늦게 일어나면 다른 뉴런이 반응한다.

WiFlow 논문의 ablation 이 정확히 이 지점을 측정했다:
TCN 을 일반 1D conv 로만 바꿔도 PCK@10 이 7.16%p 떨어진다 (91.36 -> 84.20).
반면 axial attention 제거는 0.27%p 다. 즉 시간축 모델링이 그 논문 성능의 대부분이다.

원본과 다르게 한 것:

  1. causal 이 아니다. WiFlow 는 Chomp1d 로 오른쪽을 잘라 인과성을 지킨다.
     그건 라벨이 창의 끝에 있을 때 맞는 얘기고, 여기 라벨은 창 중앙이다
     (keypoint_dataset.py: center_offset = window_size // 2).
     실시간 추론이 목적이 아니면 미래 쪽 절반을 버릴 이유가 없다.
     -> 양쪽 대칭 padding 을 쓴다.

  2. 층이 더 깊다. WiFlow 는 T=20 이라 dilation 1,2,4,8 로 충분했다.
     여기는 T=151 이라 그 수용영역(31)으로는 창의 1/5 밖에 못 본다.
     기본 스케줄은 dilation 1..32 (6층, 수용영역 127)다.

  3. groups 는 수신기 수에서 온다. rx1/rx2 를 처음부터 섞지 않고 각각 처리한 뒤
     1x1 pointwise 로 섞는다 (WiFlow 의 grouped + pointwise 구조와 같은 이유).
"""

import torch.nn as nn
import torch.nn.functional as F


def _greatest_divisor(groups, *channels):
    """channels 를 전부 나누는 groups 이하의 최대 약수.

    grouped conv 는 입출력 채널이 모두 groups 로 나누어떨어져야 한다.
    subcarrier 수(52)나 rx 수는 데이터셋마다 다르므로, 요청한 groups 를 쓸 수 없으면
    조용히 실패하는 대신 가장 가까운 약수로 내린다.
    """
    for g in range(min(groups, *channels), 0, -1):
        if all(c % g == 0 for c in channels):
            return g
    return 1


class TemporalBlock(nn.Module):
    """dilated (non-causal) conv 잔차 블록.

    grouped conv 로 그룹 안에서 시간 방향을 보고, 1x1 pointwise 로 그룹 간을 섞는다.
    """

    def __init__(self, n_in, n_out, kernel_size=3, dilation=1, groups=1, dropout=0.2):
        super().__init__()

        g = _greatest_divisor(groups, n_in, n_out)

        # 양쪽 대칭 padding -> 시간축 길이 보존, 미래 쪽도 본다
        padding = (kernel_size - 1) * dilation // 2

        self.conv1_group = nn.Conv1d(
            n_in, n_in, kernel_size, padding=padding, dilation=dilation,
            groups=_greatest_divisor(groups, n_in), bias=False,
        )
        self.bn1_group = nn.BatchNorm1d(n_in)

        self.conv1_pw = nn.Conv1d(n_in, n_out, 1, bias=False)
        self.bn1_pw = nn.BatchNorm1d(n_out)

        self.conv2_group = nn.Conv1d(
            n_out, n_out, kernel_size, padding=padding, dilation=dilation,
            groups=g, bias=False,
        )
        self.bn2_group = nn.BatchNorm1d(n_out)

        self.conv2_pw = nn.Conv1d(n_out, n_out, 1, bias=False)
        self.bn2_pw = nn.BatchNorm1d(n_out)

        self.dropout = nn.Dropout(dropout)

        self.downsample = (
            nn.Sequential(nn.Conv1d(n_in, n_out, 1, bias=False), nn.BatchNorm1d(n_out))
            if n_in != n_out
            else nn.Identity()
        )

    def forward(self, x):
        res = self.downsample(x)

        out = F.silu(self.bn1_group(self.conv1_group(x)))
        out = self.dropout(F.silu(self.bn1_pw(self.conv1_pw(out))))

        out = F.silu(self.bn2_group(self.conv2_group(out)))
        out = self.dropout(self.bn2_pw(self.conv2_pw(out)))

        return F.silu(out + res)


class TemporalConvNet(nn.Module):
    """dilation 이 2배씩 커지는 TemporalBlock 스택.

    입력 (B, C_in, T) -> 출력 (B, channels[-1], T)   [시간축 길이 보존]
    """

    def __init__(self, n_in, channels, kernel_size=3, groups=1, dropout=0.2):
        super().__init__()

        layers = []
        prev = n_in

        for i, out in enumerate(channels):
            layers.append(
                TemporalBlock(
                    prev, out,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    groups=groups,
                    dropout=dropout,
                )
            )
            prev = out

        self.network = nn.Sequential(*layers)
        self.out_channels = prev

        self.receptive_field = 1 + 2 * sum(
            (kernel_size - 1) * (2 ** i) for i in range(len(channels))
        )

    def forward(self, x):
        return self.network(x)


def default_channels(window_size):
    """창 크기에 맞춘 기본 채널/층 스케줄.

    수용영역이 창을 덮을 만큼만 층을 쌓는다. 층이 하나 늘 때마다 dilation 이 2배가
    되므로 창이 커져도 층은 log 로만 는다 (창 크기 ablation 이 싸지는 이유).
    """
    plan = [256, 192, 160, 128, 128, 128, 128, 128]

    # kernel_size=3 양방향 -> n층의 수용영역 = 1 + 4*(2^n - 1)
    n = 1
    while 1 + 4 * (2 ** n - 1) < window_size and n < len(plan):
        n += 1

    return plan[:n]
