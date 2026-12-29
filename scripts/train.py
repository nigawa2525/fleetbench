"""モデルを学習し、検証用レイアウトでのシミュレーション結果で1つ選ぶ: python scripts/train.py"""
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fleetbench import policies
from fleetbench.demand import DemandSpec
from fleetbench.ml import NumpyMLP
from fleetbench.scenarios import VALID, Scenario, robots_for

MARGINS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
THRESHOLDS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)  # B3 の移動条件
MAX_EXTRA_MOVES = 1.1  # 空走距離は B2 の1.1倍まで。動かしすぎによる改善を選ばないため


def offline(pred, d):
    """予測で選んだ行動の、教師の採点による待ち時間の増減（1判断あたり、負が良い）."""
    got, best = [], []
    for g in np.split(np.arange(len(pred)), np.flatnonzero(np.diff(d["decision"])) + 1):
        k = g[np.argmin(pred[g])]
        got.append(d["y"][k] if pred[k] < 0 else 0.0)
        best.append(min(0.0, d["y"][g].min()))
    return float(np.mean(got)), float(np.mean(best))


def simulate(name, bundle, seed, load, hot):
    spec = VALID[0]
    sc = Scenario(spec, robots_for(spec), DemandSpec(load, hot, 400), 2500, 300_000 + seed)
    sim, _ = sc.build()
    sim.run(policies.make(name, bundle), sc.steps)
    m = sim.metrics(300)
    return m["wait_mean"], m["empty_moves_per_delivery"]


if __name__ == "__main__":
    tr, va = dict(np.load("data/train.npz")), dict(np.load("data/valid.npz"))
    models, report = {}, {}
    ridge = make_pipeline(StandardScaler(), Ridge(1.0))
    gbdt = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=100, l2_regularization=1.0, random_state=0,
                                         early_stopping=False)
    scaler = StandardScaler().fit(tr["x"])
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-2, early_stopping=True, n_iter_no_change=15,
                       max_iter=300, random_state=0)
    ridge.fit(tr["x"], tr["y"]), gbdt.fit(tr["x"], tr["y"]), mlp.fit(scaler.transform(tr["x"]), tr["y"])
    models = {"ridge": ridge, "gbdt": gbdt, "mlp": NumpyMLP(scaler, mlp)}
    assert np.allclose(models["mlp"].predict(va["x"]), mlp.predict(scaler.transform(va["x"])))

    cases = [(s, load, hot) for s in range(8) for load in (0.4, 0.6, 0.8) for hot in (0.2, 0.6)]
    jobs = {("rule", 0.0): ("B2_optimal+rule", None)}
    jobs |= {(n, m): ("E_optimal+ml", {"model": models[n], "margin": m}) for n in models for m in MARGINS}
    jobs |= {("coverage", th): ("B3_optimal+coverage", {"threshold": th}) for th in THRESHOLDS}
    flat = joblib.Parallel(8)(joblib.delayed(simulate)(*jobs[k], *c) for k in jobs for c in cases)
    online = {k: np.mean(flat[i * len(cases): (i + 1) * len(cases)], axis=0) for i, k in enumerate(jobs)}

    for n, model in models.items():
        pred = model.predict(va["x"])
        one = va["x"][:5]
        t0 = time.perf_counter()
        for _ in range(300):
            model.predict(one)
        us = (time.perf_counter() - t0) / 300 * 1e6
        got, best = offline(pred, va)
        report[n] = {"valid_r2": 1 - float(((pred - va["y"]) ** 2).mean() / va["y"].var()),
                     "offline_gain": got, "offline_oracle": best, "predict_us": us,
                     "sim": {str(m): [round(float(v), 3) for v in online[n, m]] for m in MARGINS}}
    report["rule"] = {"sim": [round(float(v), 3) for v in online["rule", 0.0]]}
    report["coverage"] = {"sim": {str(th): [round(float(v), 3) for v in online["coverage", th]] for th in THRESHOLDS}}
    limit = online["rule", 0.0][1] * MAX_EXTRA_MOVES

    def choose(names):
        ok = [k for k in online if k[0] in names and online[k][1] <= limit]
        return min(ok, key=lambda k: online[k][0])

    pick, cov = choose(models), choose(["coverage"])
    report["selected"] = {"model": pick[0], "margin": pick[1], "coverage_threshold": cov[1]}
    joblib.dump({"model": models[pick[0]], "margin": pick[1], "kind": pick[0]}, "models/parking.joblib")
    json.dump({"threshold": cov[1]}, open("models/coverage.json", "w"))
    json.dump(report, open("results/training.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))
