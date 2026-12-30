"""Unity ビューア用の再生データを書き出す: python scripts/export_replay.py

結果の良い例を選ばないよう、評価（evaluate.py）の先頭の seed を固定で使う。
"""
import json
import sys
from pathlib import Path

from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import POLICIES, load_params  # noqa: E402

from fleetbench import policies  # noqa: E402
from fleetbench.demand import DemandSpec  # noqa: E402
from fleetbench.scenarios import TEST, Scenario, get_layout, robots_for  # noqa: E402
from fleetbench.sim import LIFT  # noqa: E402

START, FRAMES, SEED = 300, 600, 400_000
OUT = Path("unity/FleetBenchViewer/Assets/Resources/replay.json")
LABELS = {
    "A_nearest": ("A", "最寄りに割当・その場で待機"),
    "A_nearest+rule": ("A+", "最寄りに割当・偏りに応じて待機"),
    "B1_optimal": ("B1", "全体最適の割当・その場で待機"),
    "B2_optimal+rule": ("B2", "全体最適の割当・偏りに応じて待機"),
    "B3_optimal+coverage": ("B3", "全体最適の割当・到着時間が縮む所で待機"),
    "E_optimal+ml": ("E", "全体最適の割当・機械学習で待機"),
}


def record(name, sc):
    sim, hots = sc.build()
    pol = policies.make(name, load_params(name))
    sim.run(pol, START)
    base = (sim.empty_moves, sim.blocked, len(sim.lead_times))
    run = {"key": LABELS[name][0], "label": LABELS[name][1], "state": [], "task": [],
           "empty": [], "blocked": [], "delivered": []}
    req = {}  # (依頼時刻, 棚) -> 持ち上げたフレーム
    for f in range(FRAMES):
        sim.step(pol)
        for i in range(sim.n):
            run["state"].append((sim.cell[i] * 4 + sim.dir[i]) * 8 + sim.phase[i])
            run["task"].append(sim.task[i][1] if sim.task[i] else -1)
            if sim.task[i]:
                if sim.phase[i] <= LIFT:
                    req.setdefault(sim.task[i], -1)
                elif req.get(sim.task[i]) == -1:
                    req[sim.task[i]] = f
        for t in sim.pending:
            req.setdefault(t, -1)
        run["empty"].append(sim.empty_moves - base[0])
        run["blocked"].append(sim.blocked - base[1])
        run["delivered"].append(len(sim.lead_times) - base[2])
    run["reqT"] = [t - START for t, _ in req]
    run["reqShelf"] = [s for _, s in req]
    run["reqLift"] = list(req.values())
    return run, hots[START:START + FRAMES]


if __name__ == "__main__":
    lay = get_layout(TEST[0])
    scs = [Scenario(TEST[0], robots_for(TEST[0]), DemandSpec(load, 0.5, 400), 3000, SEED) for load in (0.4, 0.6, 0.8)]
    res = Parallel(8)(delayed(record)(n, sc) for sc in scs for n in POLICIES)
    k = len(POLICIES)
    data = {"width": lay.width, "height": lay.height, "zonesX": lay.zones_x, "zonesY": lay.zones_y,
            "shelves": lay.shelves, "stations": lay.stations,
            "scenarios": [{"label": f"稼働率 {sc.demand.load}", "robots": sc.robots, "frames": FRAMES,
                           "hotZone": res[i * k][1], "runs": [r for r, _ in res[i * k: i * k + k]]}
                          for i, sc in enumerate(scs)]}
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB")
    for sc in data["scenarios"]:
        for r in sc["runs"]:
            w = [(l if l >= 0 else FRAMES) - t for t, l in zip(r["reqT"], r["reqLift"]) if t >= 0]
            print(sc["label"], r["key"], f"待ち {sum(w) / len(w):.1f} 空走 {r['empty'][-1] / r['delivered'][-1]:.1f} 納品 {r['delivered'][-1]}")
