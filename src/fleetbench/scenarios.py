"""実験条件. 学習・検証・テストのレイアウトは重ならないように分ける."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .demand import DemandSpec, sample
from .layout import Layout, LayoutSpec
from .sim import Sim

DWELL = 3
TRAIN = [LayoutSpec(6, 4, 4, 3), LayoutSpec(6, 4, 6, 3), LayoutSpec(8, 4, 4, 4),
         LayoutSpec(8, 6, 4, 5), LayoutSpec(6, 6, 5, 4)]
VALID = [LayoutSpec(8, 4, 6, 4)]
TEST = [LayoutSpec(10, 4, 5, 5), LayoutSpec(8, 6, 6, 5), LayoutSpec(10, 6, 4, 6)]


@lru_cache(maxsize=None)
def get_layout(spec):
    return Layout(spec)


@dataclass(frozen=True)
class Scenario:
    layout: LayoutSpec
    robots: int
    demand: DemandSpec
    steps: int
    seed: int

    def build(self):
        """依頼の発生と初期配置は seed だけで決まり、配車方式によらず同じになる."""
        lay = get_layout(self.layout)
        rate = self.demand.load * self.robots / lay.mean_cycle(DWELL)
        events, hots = sample(self.demand, rate, lay.n_zones, self.steps,
                              np.random.default_rng([self.seed, 1]))
        return Sim(lay, self.robots, events, rate, seed=[self.seed, 2], dwell=DWELL), hots


def robots_for(spec, shelves_per_robot=12):
    return max(6, round(len(get_layout(spec).shelves) / shelves_per_robot))
