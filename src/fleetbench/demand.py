"""搬送依頼の発生モデル: 到着はポアソン、偏りのあるゾーンが時間とともに移る."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemandSpec:
    load: float  # 渋滞なしの処理能力に対する依頼量の割合
    hot_share: float  # 依頼のうち、集中ゾーンに固定で割り当てる割合
    hot_duration: int  # 集中ゾーンが移るまでの平均ステップ数


def sample(spec, rate, n_zones, steps, rng, hot=None):
    """[(ステップ, ゾーン, 棚選択用の乱数)] と、ステップごとの集中ゾーンを返す."""
    hot = int(rng.integers(n_zones)) if hot is None else hot
    events, hots = [], []
    counts = rng.poisson(rate, steps)
    moves = rng.random(steps) < 1 / spec.hot_duration
    for t in range(steps):
        if moves[t]:
            hot = (hot + int(rng.integers(1, n_zones))) % n_zones
        hots.append(hot)
        for _ in range(counts[t]):
            zone = hot if rng.random() < spec.hot_share else int(rng.integers(n_zones))
            events.append((t, zone, float(rng.random())))
    return events, hots
