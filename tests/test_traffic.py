import numpy as np
import networkx as nx

from fleetbench.traffic import resolve_moves


def networkx_reference(start, target):
    """RWARE 本体の解き方をそのまま写した参照実装."""
    occ = {s: i for i, s in enumerate(start)}
    g = nx.DiGraph()
    g.add_edges_from(zip(start, target))
    done = set()
    for comp in nx.weakly_connected_components(g):
        sub = g.subgraph(comp).copy()
        try:
            cyc = nx.find_cycle(sub)
            if len(cyc) != 2:
                done |= {occ[a] for a, _ in cyc if a in occ}
        except nx.NetworkXNoCycle:
            done |= {occ[c] for c in nx.dag_longest_path(sub) if c in occ}
    return done


def test_chain_cycle_swap():
    assert resolve_moves([0, 1], [1, 2], {0: 0, 1: 1}) == [True, True]
    assert resolve_moves([0, 1], [1, 0], {0: 0, 1: 1}) == [False, False]
    assert resolve_moves([0, 1, 2], [1, 2, 0], {0: 0, 1: 1, 2: 2}) == [True] * 3
    assert resolve_moves([0, 1], [1, 1], {0: 0, 1: 1}) == [False, False]


def test_matches_networkx_on_random_states():
    rng = np.random.default_rng(0)
    w = h = 6
    for _ in range(3000):
        n = int(rng.integers(2, 25))
        start = [int(c) for c in rng.choice(w * h, n, replace=False)]
        target = []
        for c in start:
            y, x = divmod(c, w)
            dx, dy = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(5)]
            target.append(min(max(y + dy, 0), h - 1) * w + min(max(x + dx, 0), w - 1))
        ok = resolve_moves(start, target, {c: i for i, c in enumerate(start)})
        got = {i for i in range(n) if ok[i]}
        ref = {i for i in networkx_reference(start, target) if target[i] != start[i]}
        # 同じ長さの列が競合したときだけ、どちらが進むかが異なりうる
        assert len(got) == len(ref)
        final = [target[i] if ok[i] else start[i] for i in range(n)]
        assert len(set(final)) == n  # 衝突なし
