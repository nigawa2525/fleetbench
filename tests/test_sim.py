import numpy as np
import pytest

from fleetbench import demand, policies
from fleetbench.layout import Layout, LayoutSpec
from fleetbench.sim import IDLE, Sim

NAMES = ["A_nearest", "A_nearest+rule", "B1_optimal", "B2_optimal+rule"]


def build(robots=15, load=0.7, steps=2000, spec=LayoutSpec(6, 4, 4, 3), seed=0):
    lay = Layout(spec)
    rate = load * robots / lay.mean_cycle(3)
    ev, _ = demand.sample(demand.DemandSpec(load, 0.5, 300), rate, lay.n_zones, steps,
                          np.random.default_rng(seed))
    return Sim(lay, robots, ev, rate, seed=seed)


@pytest.mark.parametrize("name", NAMES)
def test_no_collision_and_requests_are_conserved(name):
    sim, pol = build(), policies.make(name)
    for _ in range(2000):
        sim.step(pol)
        assert len(set(sim.cell)) == sim.n
        in_hand = sum(t is not None for t in sim.task)
        assert len(sim.pending) + in_hand == len(sim.busy_shelf)
    assert sim.arrived == len(sim.waits) + sim.metrics()["backlog"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("robots,load", [(30, 1.2), (40, 0.9)])
def test_all_requests_finish_after_demand_stops(name, robots, load):
    """依頼が止まれば必ず全部終わる = デッドロックしない.

    以前、待機場所を離れる途中のロボットの棚へ別のロボットが向かい、出入り口で
    鉢合わせして止まる不具合があった。混雑した条件を複数の seed で確認する。
    """
    for seed in range(12):
        sim = build(robots=robots, load=load, steps=300, seed=seed)
        sim.run(policies.make(name), 3000)
        assert len(sim.lead_times) == sim.arrived
        assert not sim.busy_shelf and all(p <= 1 for p in sim.phase)


def test_travel_table_matches_simulation():
    """渋滞がなければ、移動時間表どおりに到着する."""
    lay = Layout(LayoutSpec(6, 4, 4, 3))
    sim = Sim(lay, 1, [], 0.0, seed=3)
    goal = lay.shelves[-1]
    expected = int(lay.dist[goal, sim.cell[0] * 4 + sim.dir[0]])
    sim.park(0, goal)
    pol = policies.make("A_nearest")
    n = 0
    while sim.phase[0] != IDLE:
        sim.step(pol)
        n += 1
    assert n == expected > 0


def test_same_seed_same_result():
    a, b = build().run(policies.make("B2_optimal+rule"), 1000), build().run(policies.make("B2_optimal+rule"), 1000)
    assert a.metrics() == b.metrics()


def test_clone_is_independent():
    sim = build().run(policies.make("B1_optimal"), 300)
    before = (list(sim.cell), list(sim.pending), set(sim.busy_shelf), len(sim.waits))
    sim.clone().run(policies.make("B1_optimal"), 200)
    assert before == (sim.cell, sim.pending, sim.busy_shelf, len(sim.waits))
