"""台数を増やしたときの1ステップの処理時間の内訳: python scripts/benchmark.py
他の処理を動かしていない状態で実行すること。"""
import json
import statistics as st
import time

import joblib
import numpy as np
from rware.warehouse import Action, Direction, RewardType, Warehouse

from fleetbench import policies, sim as simmod
from fleetbench.demand import DemandSpec
from fleetbench.layout import LayoutSpec
from fleetbench.scenarios import Scenario, get_layout
from fleetbench.sim import DROP, LIFT
from fleetbench.traffic import resolve_moves

DIRS = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
SPEC = LayoutSpec(12, 6, 6, 10)
STEPS, WARMUP = 700, 200


def timed(fn, log):
    def f(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        log.append((time.perf_counter() - t0) * 1e6)
        return r
    return f


def make_env(lay, n, resolver):
    env = Warehouse(1, 1, 1, n, 0, 1, 1, None, None, RewardType.GLOBAL, layout=lay.to_rware(),
                    replenish_requests=False, move_resolver=resolver)
    env.reset(seed=0)
    env.request_queue = []
    return env


def sync(env, lay, cells, dirs, carrying):
    for i, a in enumerate(env.agents):
        a.y, a.x = divmod(cells[i], lay.width)
        a.dir = DIRS[dirs[i]]
        a.carrying_shelf = env.shelfs[carrying[i]] if carrying[i] is not None else None
    held = {c: i for i, c in enumerate(carrying) if c is not None}
    for k, (s, home) in enumerate(zip(env.shelfs, lay.shelves)):
        s.y, s.x = divmod(cells[held[k]] if k in held else home, lay.width)
    env._recalc_grid()


def measure(n, bundle):
    lay = get_layout(SPEC)
    lay.next_action, lay.nearest_station, lay.parking_order  # 事前計算は計測に含めない
    sim, _ = Scenario(SPEC, n, DemandSpec(0.7, 0.5, 400), STEPS, 7).build()
    log = {k: [] for k in ("step", "assign", "ml_decision", "resolve_fast", "rware_networkx", "rware_fast")}
    pol = policies.make("E_optimal+ml", bundle)
    pol.assign, pol.park = timed(pol.assign, log["assign"]), timed(pol.park, log["ml_decision"])
    orig = simmod.resolve_moves
    simmod.resolve_moves = timed(resolve_moves, log["resolve_fast"])
    envs = {"rware_networkx": make_env(lay, n, None), "rware_fast": make_env(lay, n, resolve_moves)}
    index = {c: i for i, c in enumerate(lay.shelves)}
    step = timed(sim.step, log["step"])
    for t in range(STEPS):
        if t == WARMUP:
            for v in log.values():
                v.clear()
        before = (list(sim.cell), list(sim.dir), list(sim.phase))
        carrying = [index[sim.task[i][1]] if p > LIFT else None for i, p in enumerate(sim.phase)]
        step(pol)
        if t >= WARMUP and t % 5 == 0:
            acts = [Action.TOGGLE_LOAD if p in (LIFT, DROP) else Action(a)
                    for p, a in zip(before[2], sim.last_actions)]
            for k, env in envs.items():
                sync(env, lay, before[0], before[1], carrying)
                timed(env.step, log[k])(acts)
    simmod.resolve_moves = orig
    med = {k: round(st.median(v), 1) for k, v in log.items() if v}
    return {"robots": n, **med, "step_p95": round(float(np.percentile(log["step"], 95)), 1),
            "blocked_ratio": round(sim.metrics(WARMUP)["blocked_ratio"], 4)}


if __name__ == "__main__":
    bundle = joblib.load("models/parking.joblib")
    out = {"unit": "us (median)", "layout": SPEC.name, "rows": [measure(n, bundle) for n in (10, 50, 100, 200)]}
    json.dump(out, open("results/benchmark.json", "w"), indent=2)
    print(json.dumps(out, indent=1))
