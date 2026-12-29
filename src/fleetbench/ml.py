"""待機場所を選ぶ機械学習モデル.

教師: 候補ゾーンごとに先の展開を何通りもシミュレーションし、依頼の待ち時間の合計を比べる。
      教師だけは需要の真の設定（集中ゾーンの位置など）を知っている。
生徒: 運用中に観測できる情報だけから、「今の場所に留まる場合と比べた待ち時間の増減」を予測する。
"""
import numpy as np

from . import policies
from .demand import sample
from .sim import TO_HOME, TO_PICK, TO_STATION, WORK

FEATURES = [
    "travel", "share_there", "share_here", "idle_there", "idle_here", "coming_there", "coming_here",
    "cover_there", "cover_here", "gap_there", "gap_here", "n_idle", "idle_ratio",
    "rate_x_travel", "rate_x_cycle_per_robot", "mean_travel",
    "benefit_there", "loss_here",
    "gain_idle", "gain_all", "reach_idle", "reach_all", "rate_x_gain", "gain_minus_travel",
]


def features(sim, robot, cands):
    lay = sim.layout
    dist, state = lay.dist, sim.cell[robot] * 4 + sim.dir[robot]
    share, idle = sim.zone_share(), policies.idle_by_zone(sim, exclude=robot)
    others = [i for i in sim.free_robots() if i != robot]
    ostates = [sim.target[i] * 4 + sim.dir[i] for i in others]
    coming = [0] * lay.n_zones  # 搬送を終えて戻ってくるロボット
    for i in range(sim.n):
        if sim.phase[i] in (TO_PICK, TO_STATION, WORK, TO_HOME):
            coming[lay.zone_of(sim.task[i][1])] += 1
    scale = lay.width + lay.height
    rate = sim.arrived / (sim.t + 1)
    total = len(others) + 1

    def cover(z):  # そのゾーンの中心へ、他の空きロボットが最短で何ステップか
        c = lay.parking_order[z][0]
        return min((int(dist[c, s]) for s in ostates), default=4 * scale) / scale

    here = lay.zone_of(sim.target[robot])
    cover_here = cover(here)
    load = rate * lay_cycle(lay, sim.dwell) / sim.n
    gain, base = policies.response_gain(sim, robot, cands)
    rows = []
    for (z, c), g in zip(cands, gain):
        d = int(dist[c, state])
        cover_z = cover(z)
        rows.append((
            d / scale, share[z], share[here], idle[z], idle[here], coming[z], coming[here],
            cover_z, cover_here, share[z] * total - idle[z], share[here] * total - idle[here],
            len(others), len(others) / sim.n, rate * d, load, scale / 40,
            rate * share[z] * cover_z * scale, rate * share[here] * cover_here * scale,
            g[0], g[1], base[0], base[1], rate * g[1], g[1] - rate * d,
        ))
    return np.array(rows, dtype=float)


_cycle = {}


def lay_cycle(lay, dwell):
    key = (lay.spec, dwell)
    if key not in _cycle:
        _cycle[key] = lay.mean_cycle(dwell)
    return _cycle[key]


def rollout_advantage(sim, robot, cands, demand, hot, rng, futures=32, horizon=60):
    """各候補の（留まる場合に対する）待ち時間合計の差。負なら移動したほうがよい.

    同じ未来の依頼列を全候補に使い、偶然の差を減らす。horizon は
    scripts/check_teacher_noise.py の計測に基づく（長いと1台の配置の影響が雑音に埋もれる）。
    """
    pol = policies.make("B2_optimal+rule")
    diff = np.zeros((futures, len(cands)))
    for f in range(futures):
        events, _ = sample(demand, sim.rate, sim.layout.n_zones, horizon, rng, hot=hot)
        events = [(t + sim.t, z, u) for t, z, u in events]
        cost = []
        for cell in [None] + [c for _, c in cands]:
            s = sim.clone()
            s.events, s.event_i, s.waits, s.lead_times = events, 0, [], []
            s.decided[robot] = s.t
            if cell is not None:
                s.park(robot, cell)
            s.run(pol, horizon)
            m = s.metrics()
            cost.append(m["wait_mean"] * m["requests"] if m["requests"] else 0.0)
        diff[f] = np.array(cost[1:]) - cost[0]
    return diff.mean(axis=0), diff.std(axis=0, ddof=1) / futures**0.5


class NumpyMLP:
    """学習済み MLP の推論だけを numpy で行う（scikit-learn の呼び出しコストを避ける）."""

    def __init__(self, scaler, mlp):
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.layers = [(w.copy(), b.copy()) for w, b in zip(mlp.coefs_, mlp.intercepts_)]

    def predict(self, x):
        x = (x - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w + b, 0)
        w, b = self.layers[-1]
        return (x @ w + b).ravel()


class MLParking:
    def __init__(self, bundle):
        self.model, self.margin = bundle["model"], bundle["margin"]

    def __call__(self, sim, robot):
        cands = policies.candidates(sim, robot)
        if not cands:
            return None
        y = self.model.predict(features(sim, robot, cands))
        k = int(np.argmin(y))
        return cands[k][0] if y[k] < -self.margin else None


class TeacherParking:
    """教師をそのまま運用した場合の参考値（真の需要設定を使うので実運用はできない）."""

    def __init__(self, scenario, hots, futures=32, horizon=60):
        self.demand, self.hots = scenario.demand, hots
        self.rng = np.random.default_rng([scenario.seed, 3])
        self.futures, self.horizon = futures, horizon

    def __call__(self, sim, robot):
        cands = policies.candidates(sim, robot)
        if not cands:
            return None
        y, _ = rollout_advantage(sim, robot, cands, self.demand, self.hots[sim.t], self.rng,
                                 self.futures, self.horizon)
        k = int(np.argmin(y))
        return cands[k][0] if y[k] < 0 else None
