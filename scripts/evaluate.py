"""未知レイアウトで全方式を同じ依頼列で比較する: python scripts/evaluate.py [--teacher]"""
import argparse
import csv
import json
import time

import joblib
import numpy as np

from fleetbench import ml, policies
from fleetbench.demand import DemandSpec
from fleetbench.scenarios import TEST, Scenario, robots_for

POLICIES = ["A_nearest", "A_nearest+rule", "B1_optimal", "B2_optimal+rule", "B3_optimal+coverage", "E_optimal+ml"]
WARMUP = 300


def load_params(name):
    if "ml" in name:
        return joblib.load("models/parking.joblib")
    return json.load(open("models/coverage.json")) if "coverage" in name else None


def run(name, sc):
    sim, hots = sc.build()
    if name == "T_teacher":
        pol = policies.Policy(policies.assign_optimal, ml.TeacherParking(sc, hots), name)
    else:
        pol = policies.make(name, load_params(name))
    sim.run(pol, sc.steps)
    pt = np.array(pol.park_times) * 1e6
    return {"policy": name, "layout": sc.layout.name, "robots": sc.robots, "load": sc.demand.load,
            "hot_share": sc.demand.hot_share, "hot_duration": sc.demand.hot_duration, "seed": sc.seed,
            **sim.metrics(WARMUP), "park_decisions": len(pt),
            "park_us_median": float(np.median(pt)) if len(pt) else ""}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--teacher", action="store_true", help="教師の先読みをそのまま運用した参考値も測る（遅い）")
    a = ap.parse_args()
    t0 = time.time()
    if a.teacher:
        names, out = ["B1_optimal", "B2_optimal+rule", "B3_optimal+coverage", "E_optimal+ml", "T_teacher"], "results/teacher.csv"
        scs = [Scenario(TEST[0], robots_for(TEST[0]), DemandSpec(load, 0.5, 400), 1200, 500_000 + s)
               for load in (0.4, 0.6, 0.8) for s in range(8)]
    else:
        names, out = POLICIES, "results/evaluation.csv"
        # hot_share 0.9・150ステップで移動 は、学習範囲（0〜0.8・150〜800）の端より厳しい条件
        scs = [Scenario(spec, robots_for(spec), DemandSpec(load, hot, dur), 3000, 400_000 + s)
               for spec in TEST for load in (0.4, 0.6, 0.8)
               for hot, dur in ((0.0, 400), (0.5, 400), (0.9, 150)) for s in range(a.seeds)]
    jobs = [(n, sc) for sc in scs for n in names]
    rows = joblib.Parallel(a.jobs)(joblib.delayed(run)(*j) for j in jobs)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} 実行 / {time.time() - t0:.0f}s")
