"""搬送ロボット群の離散時間シミュレータ.

1搬送 = 棚へ移動 -> 持ち上げ -> ステーションへ -> 作業待ち -> 元の場所へ返却。
ロボットの動きは RWARE（third_party/）と同じ規則で、tests/test_rware_parity.py で
両者の軌跡が一致することを確認している。
"""
import copy

import numpy as np

from .layout import FORWARD, LEFT, RIGHT
from .traffic import resolve_moves

IDLE, PARKING, TO_PICK, LIFT, TO_STATION, WORK, TO_HOME, DROP = range(8)
SHARE_DECAY = 0.99  # 需要の偏りの推定に使う指数移動平均


class Sim:
    def __init__(self, layout, n_robots, events, rate, seed=0, dwell=3):
        if n_robots > len(layout.shelves) // 2:
            raise ValueError("ロボットが棚の数に対して多すぎます")
        self.layout, self.n, self.rate, self.dwell = layout, n_robots, rate, dwell
        self.events, self.event_i = events, 0
        rng = np.random.default_rng(seed)
        self.cell = [int(c) for c in rng.choice(layout.shelves, n_robots, replace=False)]
        self.dir = [int(d) for d in rng.integers(4, size=n_robots)]
        self.phase = [IDLE] * n_robots
        self.target = list(self.cell)
        self.task = [None] * n_robots  # (依頼時刻, 棚)
        self.timer = [0] * n_robots
        self.decided = [-10**6] * n_robots  # 最後に待機場所を判断した時刻
        self.t = 0
        self.pending = []  # 未割当の依頼 (時刻, 棚)
        self.busy_shelf = set()  # 依頼済み〜返却完了の棚
        self.reserved = set(self.cell)  # 待機中/待機場所へ移動中のロボットが使う棚下
        self.zone_ema = [1.0 / layout.n_zones] * layout.n_zones
        # 集計
        self.arrived = 0
        self.waits = []  # (依頼時刻, 持ち上げまでの待ち時間)
        self.lead_times = []  # (依頼時刻, 納品までの時間)
        self.blocked = self.empty_moves = self.loaded_moves = 0

    def clone(self):
        c = copy.copy(self)
        for k in ("cell", "dir", "phase", "target", "task", "timer", "decided", "pending",
                  "zone_ema", "waits", "lead_times"):
            setattr(c, k, list(getattr(self, k)))
        c.busy_shelf, c.reserved = set(self.busy_shelf), set(self.reserved)
        return c

    # --- 配車方式から使う操作 ---
    def free_robots(self):
        return [i for i in range(self.n) if self.phase[i] <= PARKING]

    def assign(self, robot, task):
        self.pending.remove(task)
        self.reserved.discard(self.target[robot])
        self.task[robot], self.target[robot], self.phase[robot] = task, task[1], TO_PICK

    def park(self, robot, cell):
        self.reserved.discard(self.target[robot])
        self.reserved.add(cell)
        self.target[robot], self.phase[robot] = cell, PARKING

    def leaving_cells(self):
        """別の場所へ向かうロボットがまだ残っているセル.

        ここへ別のロボットを向かわせると、出入り口で鉢合わせして永久に動けなくなる。
        """
        return {c for c, t in zip(self.cell, self.target) if c != t}

    def parking_cell(self, zone, robot):
        leaving = self.leaving_cells()
        for c in self.layout.parking_order[zone]:
            if c == self.target[robot] or not (
                c in self.reserved or c in self.busy_shelf or c in leaving):
                return c
        return None

    def zone_share(self):
        s = sum(self.zone_ema)
        return [z / s for z in self.zone_ema]

    # --- 進行 ---
    def _arrivals(self):
        lay = self.layout
        self.zone_ema = [z * SHARE_DECAY + 1e-4 for z in self.zone_ema]
        while self.event_i < len(self.events) and self.events[self.event_i][0] <= self.t:
            _, zone, u = self.events[self.event_i]
            self.event_i += 1
            self.arrived += 1
            ng = self.busy_shelf | self.leaving_cells()
            free = [c for c in lay.zone_shelves[zone] if c not in ng]
            if not free:
                free = [c for c in lay.shelves if c not in ng]
            if not free:
                raise RuntimeError("依頼できる棚がありません（過負荷）")
            shelf = free[int(u * len(free))]
            self.busy_shelf.add(shelf)
            self.zone_ema[zone] += 1 - SHARE_DECAY
            task = (self.t, shelf)
            self.pending.append(task)
            # 棚下に待機中（または向かっている）ロボットがいれば、必ずそのロボットが担当する。
            # 別のロボットを向かわせると出入り口で鉢合わせするため、全方式で共通。
            if shelf in self.reserved:
                for i in range(self.n):
                    if self.phase[i] <= PARKING and self.target[i] == shelf:
                        self.assign(i, task)
                        break

    def step(self, policy):
        self._arrivals()
        policy.act(self)
        lay, nxt = self.layout, self.layout.next_action
        cell, dir_, phase, target = self.cell, self.dir, self.phase, self.target
        actions = [0] * self.n
        dest = list(cell)
        width = lay.width
        for i in range(self.n):
            if phase[i] in (PARKING, TO_PICK, TO_STATION, TO_HOME):
                a = nxt[target[i]][cell[i] * 4 + dir_[i]]
                actions[i] = a
                if a == FORWARD:
                    dest[i] = cell[i] + (-width, 1, width, -1)[dir_[i]]
        ok = resolve_moves(cell, dest, {c: i for i, c in enumerate(cell)})
        self.last_actions = actions
        for i, a in enumerate(actions):
            p = phase[i]
            if a == FORWARD:
                if not ok[i]:
                    self.blocked += 1
                    continue
                cell[i] = dest[i]
                if p in (TO_STATION, TO_HOME):
                    self.loaded_moves += 1
                else:
                    self.empty_moves += 1
            elif a == LEFT:
                dir_[i] = (dir_[i] + 3) % 4
            elif a == RIGHT:
                dir_[i] = (dir_[i] + 1) % 4
            elif p == LIFT:
                self.waits.append((self.task[i][0], self.t - self.task[i][0]))
                phase[i], target[i] = TO_STATION, lay.nearest_station[cell[i]]
                continue
            elif p == WORK:
                self.timer[i] -= 1
                if self.timer[i] <= 0:
                    phase[i], target[i] = TO_HOME, self.task[i][1]
                continue
            elif p == DROP:
                self.busy_shelf.discard(cell[i])
                self.reserved.add(cell[i])
                phase[i], self.task[i], self.decided[i] = IDLE, None, -10**6
                continue
            if phase[i] != IDLE and cell[i] == target[i]:
                if p == PARKING:
                    phase[i] = IDLE
                elif p == TO_PICK:
                    phase[i] = LIFT
                elif p == TO_HOME:
                    phase[i] = DROP
                elif p == TO_STATION:
                    phase[i], self.timer[i] = WORK, self.dwell
                    self.lead_times.append((self.task[i][0], self.t - self.task[i][0]))
        self.t += 1

    def run(self, policy, steps):
        for _ in range(steps):
            self.step(policy)
        return self

    def metrics(self, warmup=0):
        """warmup 以降に届いた依頼を対象に集計。未完了の依頼も現時点までの待ちとして含める."""
        open_ = [t for t, _ in self.pending] + [
            self.task[i][0] for i in range(self.n) if self.phase[i] in (TO_PICK, LIFT)]
        w = [x for t, x in self.waits if t >= warmup] + [self.t - t for t in open_ if t >= warmup]
        lead = [x for t, x in self.lead_times if t >= warmup]
        moves = self.empty_moves + self.loaded_moves
        return {
            "requests": len(w),
            "wait_mean": float(np.mean(w)) if w else float("nan"),
            "wait_p95": float(np.percentile(w, 95)) if w else float("nan"),
            "lead_mean": float(np.mean(lead)) if lead else float("nan"),
            "delivered": len(self.lead_times),
            "backlog": len(open_),
            "empty_moves_per_delivery": self.empty_moves / max(1, len(self.lead_times)),
            "blocked_ratio": self.blocked / max(1, moves + self.blocked),
        }
