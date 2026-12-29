"""教師データを作る: python scripts/generate_data.py --runs 320"""
import argparse
import time

import numpy as np
from joblib import Parallel, delayed

from fleetbench import ml, policies
from fleetbench.demand import DemandSpec
from fleetbench.scenarios import TRAIN, VALID, Scenario, robots_for

WARMUP, STEPS, PER_RUN = 300, 1500, 20


def one_run(seed, specs):
    rng = np.random.default_rng([seed, 9])
    spec = specs[seed % len(specs)]
    sc = Scenario(spec, robots_for(spec, rng.uniform(9, 18)),
                  DemandSpec(rng.uniform(0.3, 0.9), rng.uniform(0, 0.8), int(rng.integers(150, 800))),
                  STEPS, seed)
    sim, hots = sc.build()
    rows = []
    sample_at = set(rng.choice(np.arange(WARMUP, STEPS - 1), PER_RUN * 3, replace=False).tolist())
    explore = rng.uniform(0, 0.6)  # ルールが作らない配置も学習できるよう、一部はランダムに動かす

    def park(s, robot):
        if s.t in sample_at and len(rows) < PER_RUN:
            sample_at.discard(s.t)
            c = policies.candidates(s, robot)
            if c:
                y, se = ml.rollout_advantage(s, robot, c, sc.demand, hots[s.t], rng)
                rows.append((ml.features(s, robot, c), y, se))
        if rng.random() < explore:
            return int(rng.integers(s.layout.n_zones))
        return policies.park_rule(s, robot)

    sim.run(policies.Policy(policies.assign_optimal, park), STEPS)
    return seed, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=320)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    for split, specs, runs, base in (("train", TRAIN, a.runs, 100_000), ("valid", VALID, a.runs // 5, 200_000)):
        t0 = time.time()
        res = Parallel(a.jobs)(delayed(one_run)(base + i, specs) for i in range(runs))
        flat = [(seed, *r) for seed, rows in res for r in rows]
        group = np.concatenate([[g] * len(r[2]) for g, r in enumerate(flat)])
        np.savez_compressed(f"{a.out}/{split}.npz", x=np.vstack([r[1] for r in flat]),
                            y=np.concatenate([r[2] for r in flat]), se=np.concatenate([r[3] for r in flat]),
                            decision=group, run=np.array([r[0] for r in flat])[group])
        print(f"{split}: 判断 {len(flat)} 件 / 候補 {len(group)} 行 / {time.time() - t0:.0f}s")
