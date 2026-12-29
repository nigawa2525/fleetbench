"""教師の先読みの長さごとに、採点に占める信号の割合を測る（検証用レイアウトのみ使用）.

信号の分散 = 採点の分散 - 未来の抽選による誤差分散（標準誤差の2乗の平均）
計算量（未来の本数×長さ）はどの設定でも同じにそろえる。
"""
import numpy as np
from joblib import Parallel, delayed

from fleetbench import ml, policies
from fleetbench.demand import DemandSpec
from fleetbench.scenarios import VALID, Scenario, robots_for

SETTINGS = [(200, 16), (100, 32), (60, 53), (40, 80), (25, 128)]


def one(seed):
    spec = VALID[0]
    rng = np.random.default_rng([seed, 11])
    sc = Scenario(spec, robots_for(spec), DemandSpec(rng.uniform(0.3, 0.9), rng.uniform(0, 0.8), 400), 900, 600_000 + seed)
    sim, hots = sc.build()
    out = []

    def park(s, r):
        if s.t > 300 and len(out) < 4 and rng.random() < 0.05:
            c = policies.candidates(s, r)
            out.append([ml.rollout_advantage(s, r, c, sc.demand, hots[s.t], rng, f, h) for h, f in SETTINGS])
        return policies.park_rule(s, r)

    sim.run(policies.Policy(policies.assign_optimal, park), sc.steps)
    return out


if __name__ == "__main__":
    res = [d for r in Parallel(9)(delayed(one)(s) for s in range(72)) for d in r]
    print(f"判断 {len(res)} 件")
    for i, (h, f) in enumerate(SETTINGS):
        y = np.concatenate([d[i][0] for d in res])
        se = np.concatenate([d[i][1] for d in res])
        sig = max(0.0, y.var() - (se**2).mean())
        print(f"先読み{h:4d} x 未来{f:4d}本: 採点の標準偏差 {y.std():5.2f} 誤差 {np.sqrt((se**2).mean()):5.2f} 信号の割合 {sig / y.var():.0%} 平均 {y.mean():+.2f}")
