"""配車方式. 割当（どのロボットが運ぶか）と待機配置（空きロボットをどこで待たせるか）に分ける."""
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sim import LIFT, TO_STATION, WORK

DECIDE_EVERY = 25  # 空きロボットの待機場所を見直す間隔
AGING = 0.5  # 依頼が古いほど優先する重み


def assign_nearest(sim):
    """古い依頼から順に、最も早く着ける空きロボットを割り当てる（ベースライン）."""
    free = sim.free_robots()
    for task in list(sim.pending):
        if not free:
            return
        d = sim.layout.dist[task[1]]
        r = min(free, key=lambda i: d[sim.cell[i] * 4 + sim.dir[i]])
        free.remove(r)
        sim.assign(r, task)


def assign_optimal(sim):
    """未割当の依頼と空きロボットの組合せ全体で、移動時間の合計を最小化する."""
    free = sim.free_robots()
    if not free or not sim.pending:
        return
    states = [sim.cell[i] * 4 + sim.dir[i] for i in free]
    tasks = list(sim.pending)
    cost = sim.layout.dist[np.ix_([s for _, s in tasks], states)].astype(float)
    cost -= AGING * np.array([[sim.t - t] for t, _ in tasks])
    for a, b in zip(*linear_sum_assignment(cost)):
        sim.assign(free[b], tasks[a])


class Policy:
    def __init__(self, assign, park=None, name=""):
        self.assign, self.park, self.name = assign, park, name
        self.park_times = []

    def act(self, sim):
        if sim.pending:
            self.assign(sim)
        if self.park is None or sim.pending:
            return
        for i in sim.free_robots():
            if sim.t - sim.decided[i] >= DECIDE_EVERY:
                sim.decided[i] = sim.t
                t0 = time.perf_counter()
                zone = self.park(sim, i)
                self.park_times.append(time.perf_counter() - t0)
                move_to_zone(sim, i, zone)


def move_to_zone(sim, robot, zone):
    if zone is None or zone == sim.layout.zone_of(sim.target[robot]):
        return
    cell = sim.parking_cell(zone, robot)
    if cell is not None:
        sim.park(robot, cell)


def idle_by_zone(sim, exclude=None):
    out = [0] * sim.layout.n_zones
    for i in sim.free_robots():
        if i != exclude:
            out[sim.layout.zone_of(sim.target[i])] += 1
    return out


def park_rule(sim, robot):
    """最近の依頼の偏りに比例した台数を目標に、不足が最も大きいゾーンへ送る."""
    idle = idle_by_zone(sim, exclude=robot)
    share = sim.zone_share()
    total = sum(idle) + 1
    gap = [s * total - n for s, n in zip(share, idle)]
    here = sim.layout.zone_of(sim.target[robot])
    best = max(range(len(gap)), key=gap.__getitem__)
    return best if gap[best] > gap[here] + 0.5 else None


def candidates(sim, robot):
    """移動先の候補 [(ゾーン, 待機セル)]。今いるゾーンは含めない."""
    here = sim.layout.zone_of(sim.target[robot])
    out = []
    for z in range(sim.layout.n_zones):
        if z != here:
            c = sim.parking_cell(z, robot)
            if c is not None:
                out.append((z, c))
    return out


def time_until_home(sim, i):
    """搬送中のロボットが棚を返し終えるまでの、渋滞なしの見込み時間."""
    lay, phase = sim.layout, sim.phase[i]
    state, home = sim.cell[i] * 4 + sim.dir[i], sim.task[i][1]
    st = lay.nearest_station[home]
    if phase <= LIFT:
        return int(lay.dist[home, state]) + int(lay.dist[st, home * 4]) + sim.dwell + int(lay.dist[home, st * 4 + 1]) + 2
    if phase == TO_STATION:
        return int(lay.dist[st, state]) + sim.dwell + int(lay.dist[home, st * 4 + 1]) + 1
    return int(lay.dist[home, state]) + 1 + (sim.timer[i] if phase == WORK else 0)


def response_gain(sim, robot, cands):
    """次の依頼に最も早く着ける時間の期待値が、候補へ動くとどれだけ縮むか（正が良い）.

    返り値: 候補ごとの [空きロボットだけで計算した値, 搬送から戻るロボットも含めた値] と、
    留まった場合の期待到着時間2種。
    """
    lay, sd = sim.layout, sim.layout.shelf_dist
    share = np.array(sim.zone_share())
    w = (share / np.bincount(lay.shelf_zone, minlength=lay.n_zones))[lay.shelf_zone]
    idle = [sim.target[i] for i in sim.free_robots() if i != robot]
    far = float(lay.width + lay.height) * 4
    m_idle = sd[:, idle].min(axis=1) if idle else np.full(len(w), far)
    busy = [i for i in range(sim.n) if sim.task[i] is not None]
    m_all = m_idle
    if busy:
        back = sd[:, [sim.task[i][1] for i in busy]] + np.array([time_until_home(sim, i) for i in busy])
        m_all = np.minimum(m_idle, back.min(axis=1))
    stay = sd[:, sim.target[robot]]
    new = sd[:, [c for _, c in cands]]
    base = [float(w @ np.minimum(m, stay)) for m in (m_idle, m_all)]
    gain = np.stack([b - w @ np.minimum(m[:, None], new) for b, m in zip(base, (m_idle, m_all))], axis=1)
    return gain, base


class CoverageParking:
    """強いルール: 期待到着時間が threshold ステップ以上縮む場合だけ、最も縮むゾーンへ動かす."""

    def __init__(self, threshold):
        self.threshold = threshold

    def __call__(self, sim, robot):
        cands = candidates(sim, robot)
        if not cands:
            return None
        g = response_gain(sim, robot, cands)[0][:, 1]
        k = int(np.argmax(g))
        return cands[k][0] if g[k] > self.threshold else None


def make(name, model=None):
    if name == "A_nearest":
        return Policy(assign_nearest, None, name)
    if name == "A_nearest+rule":
        return Policy(assign_nearest, park_rule, name)
    if name == "B1_optimal":
        return Policy(assign_optimal, None, name)
    if name == "B2_optimal+rule":
        return Policy(assign_optimal, park_rule, name)
    if name == "B3_optimal+coverage":
        return Policy(assign_optimal, CoverageParking(model["threshold"]), name)
    if name == "E_optimal+ml":
        from .ml import MLParking
        return Policy(assign_optimal, MLParking(model), name)
    raise ValueError(name)
