"""自作シミュレータの動きを、改修した RWARE 上で同じ行動を再生して照合する."""
import numpy as np
import pytest
from rware.warehouse import Action, Direction, ImageLayer, RewardType, Warehouse

from fleetbench import demand, policies
from fleetbench.layout import Layout, LayoutSpec
from fleetbench.sim import DROP, LIFT, TO_HOME, TO_STATION, WORK, Sim
from fleetbench.traffic import resolve_moves

DIRS = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]


@pytest.mark.parametrize("policy", ["A_nearest", "B2_optimal+rule"])
def test_same_trajectory_as_rware(policy):
    lay = Layout(LayoutSpec(6, 4, 4, 3))
    rate = 0.8 * 12 / lay.mean_cycle(3)
    events, _ = demand.sample(demand.DemandSpec(0.8, 0.5, 200), rate, lay.n_zones, 1500,
                              np.random.default_rng(1))
    sim = Sim(lay, 12, events, rate, seed=1)
    env = Warehouse(1, 1, 1, 12, 0, 1, 1, None, None, RewardType.GLOBAL, layout=lay.to_rware(),
                    replenish_requests=False, move_resolver=resolve_moves)
    env.reset(seed=0)
    env.request_queue = []
    for a, c, d in zip(env.agents, sim.cell, sim.dir):
        a.y, a.x = divmod(c, lay.width)
        a.dir = DIRS[d]
    env._recalc_grid()
    pol = policies.make(policy)
    for _ in range(1500):
        before = list(sim.phase)
        sim.step(pol)
        acts = []
        for i, a in enumerate(sim.last_actions):
            toggle = before[i] == LIFT or before[i] == DROP
            acts.append(Action.TOGGLE_LOAD if toggle else Action(a))
        env.step(acts)
        assert [a.y * lay.width + a.x for a in env.agents] == sim.cell
        assert [DIRS.index(a.dir) for a in env.agents] == sim.dir
        carrying = [p in (TO_STATION, WORK, TO_HOME, DROP) for p in sim.phase]
        assert [a.carrying_shelf is not None for a in env.agents] == carrying
    assert env.blocked_moves == sim.blocked > 0
    assert len(sim.lead_times) > 50


@pytest.mark.parametrize("layer", [ImageLayer.AGENT_DIRECTION, ImageLayer.AGENT_LOAD])
def test_image_layer_marks_agent_position(layer):
    """上流の不具合の回帰テスト: 縦長の倉庫で x と y が入れ替わっていた."""
    env = Warehouse(3, 8, 3, 1, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset(seed=0)
    a = env.agents[0]
    a.x, a.y, a.carrying_shelf = 0, 20, env.shelfs[0]
    env._recalc_grid()
    img = env.get_global_image([layer], recompute=True)[0]
    assert np.argwhere(img).tolist() == [[20, 0]]
