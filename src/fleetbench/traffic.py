"""1ステップ分の移動の競合解決（どのロボットが前進できるか）.

RWARE は毎ステップ networkx のグラフを作って解くが、各ロボットの行き先は1つ
なので「ロボット -> 行き先にいるロボット」を辿るだけで同じ規則を計算できる。

規則（RWARE と同じ）
- 停止中のロボットに塞がれた列は動けない
- 輪になった列は全員が同時に進む。ただし2台の正面衝突（入れ替わり）は不可
- 空きセルへ向かう列が合流するときは、最も長い列だけが進む
唯一の違いは、同じ長さの列が競合したときに番号の小さいロボットを優先する点。
"""


def resolve_moves(start, target, occupant):
    """start/target: ロボットごとのセル番号。occupant: セル番号 -> ロボット番号の辞書。

    前進できるロボットの bool リストを返す（停止中のロボットは False）。
    """
    n = len(start)
    ok = [False] * n
    # state: 0=未訪問, 1=探索中, 2=確定
    state = [0] * n
    root = [None] * n  # 空きセルに到達する場合、そのセル番号
    depth = [0] * n
    for i in range(n):
        if state[i]:
            continue
        path = []
        j = i
        while True:
            state[j] = 1
            path.append(j)
            if target[j] == start[j]:
                r, d = None, 0
                break
            k = occupant.get(target[j], -1)
            if k < 0:
                r, d = target[j], 0
                break
            if state[k] == 1:  # 今の経路上に戻った = 輪
                cycle = path[path.index(k):]
                if len(cycle) > 2:
                    for c in cycle:
                        ok[c] = True
                r, d = None, 0
                break
            if state[k] == 2:
                r, d = root[k], depth[k]
                break
            j = k
        for j in reversed(path):
            d += 1
            root[j], depth[j], state[j] = r, d, 2

    longest = {}
    for i in range(n):
        r = root[i]
        if r is not None and (r not in longest or depth[i] > depth[longest[r]]):
            longest[r] = i
    for i in longest.values():
        while i >= 0:
            ok[i] = True
            i = occupant.get(target[i], -1)
    return ok
