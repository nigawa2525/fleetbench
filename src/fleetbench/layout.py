"""倉庫レイアウトと、一方通行を守った移動時間表.

通路はすべて幅1・一方通行（縦横とも交互、外周は時計回り）。縦横の通路数を偶数に
すると、どこからどこへでも到達でき、正面衝突も起きない。棚へは縦の通路から出入りする。
"""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# 向き: 上, 右, 下, 左（時計回り）
DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
STAY, FORWARD, LEFT, RIGHT = 0, 1, 2, 3


@dataclass(frozen=True)
class LayoutSpec:
    v_aisles: int  # 縦通路の本数（偶数）
    h_aisles: int  # 横通路の本数（偶数）
    block_h: int  # 棚ブロックの高さ
    stations: int  # 作業ステーション数

    @property
    def name(self):
        return f"{self.v_aisles}x{self.h_aisles}x{self.block_h}_s{self.stations}"


@dataclass
class Layout:
    spec: LayoutSpec
    zones_x: int = 3
    zones_y: int = 2
    width: int = field(init=False)
    height: int = field(init=False)

    def __post_init__(self):
        s = self.spec
        if s.v_aisles % 2 or s.h_aisles % 2:
            raise ValueError("通路の本数は縦横とも偶数にしてください")
        self.width = 3 * (s.v_aisles - 1) + 1
        self.height = (s.block_h + 1) * (s.h_aisles - 1) + 1
        self.n_cells = self.width * self.height
        self.n_zones = self.zones_x * self.zones_y
        self.shelves = [
            y * self.width + x
            for y in range(self.height)
            for x in range(self.width)
            if not self.is_street(x, y)
        ]
        # ステーションは上下の外周通路に、交差点を避けて等間隔に置く
        slots = [x for x in range(self.width) if x % 3 == 1]
        self.stations = []
        rows = [self.height - 1, 0]
        for k, row in enumerate(rows):
            m = (s.stations + 1 - k) // 2
            for i in range(m):
                self.stations.append(row * self.width + slots[(2 * i + 1) * len(slots) // (2 * m)])
        if len(set(self.stations)) != s.stations:
            raise ValueError("ステーション数がレイアウトに対して多すぎます")

    def is_street(self, x, y):
        return x % 3 == 0 or y % (self.spec.block_h + 1) == 0

    def zone_of(self, cell):
        y, x = divmod(cell, self.width)
        return (y * self.zones_y // self.height) * self.zones_x + x * self.zones_x // self.width

    def can_go(self, x, y, d):
        nx, ny = x + DX[d], y + DY[d]
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return False
        here, there = self.is_street(x, y), self.is_street(nx, ny)
        if here and there:
            if d in (0, 2):
                return x % 3 == 0 and d == (0 if (x // 3) % 2 == 0 else 2)
            row = self.spec.block_h + 1
            return y % row == 0 and d == (1 if (y // row) % 2 == 0 else 3)
        if here != there:  # 棚の出入りは縦通路からの横移動だけ
            street_x = x if here else nx
            return d in (1, 3) and street_x % 3 == 0
        return False

    @cached_property
    def _tables(self):
        n, src, dst = self.n_cells, [], []
        fwd = np.full(n * 4, -1)
        for c in range(n):
            y, x = divmod(c, self.width)
            for d in range(4):
                s = c * 4 + d
                for t in (c * 4 + (d + 3) % 4, c * 4 + (d + 1) % 4):
                    src.append(s), dst.append(t)
                if self.can_go(x, y, d):
                    t = (c + DY[d] * self.width + DX[d]) * 4 + d
                    fwd[s] = t
                    src.append(s), dst.append(t)
                src.append(s), dst.append(4 * n + c)  # 向きは問わず到着
        size = 5 * n
        g = csr_matrix((np.ones(len(src)), (dst, src)), shape=(size, size))  # 逆向きグラフ
        dist = dijkstra(g, unweighted=True, indices=range(4 * n, 5 * n))[:, : 4 * n] - 1
        if not np.isfinite(dist).all():
            raise ValueError("到達できないセルがあります")
        dist = dist.astype(np.int16)  # [目的地セル, 状態]
        s = np.arange(4 * n)
        left, right = s - s % 4 + (s + 3) % 4, s - s % 4 + (s + 1) % 4
        act = np.zeros_like(dist, dtype=np.uint8)
        act[dist[:, right] == dist - 1] = RIGHT
        act[dist[:, left] == dist - 1] = LEFT
        has = fwd >= 0
        f = np.zeros_like(act, dtype=bool)
        f[:, has] = dist[:, fwd[has]] == dist[:, has] - 1
        act[f] = FORWARD
        act[dist == 0] = STAY
        return dist, [a.tobytes() for a in act]

    @property
    def dist(self):
        """dist[目的地セル, セル*4+向き] = 渋滞がないときの所要ステップ数."""
        return self._tables[0]

    @property
    def next_action(self):
        return self._tables[1]

    @cached_property
    def nearest_station(self):
        """棚の中（通路を向いた状態）から最も早く着けるステーション."""
        d = self.dist[self.stations].reshape(len(self.stations), self.n_cells, 4).min(axis=2)
        return [self.stations[i] for i in d.argmin(axis=0)]

    @cached_property
    def shelf_dist(self):
        """shelf_dist[棚の順番, セル] = そのセルで待機中のロボットが棚に着くまでの時間（向きは平均）."""
        return self.dist[self.shelves].reshape(len(self.shelves), self.n_cells, 4).mean(axis=2)

    @cached_property
    def shelf_zone(self):
        return np.array([self.zone_of(c) for c in self.shelves])

    @cached_property
    def zone_shelves(self):
        z = [[] for _ in range(self.n_zones)]
        for c in self.shelves:
            z[self.zone_of(c)].append(c)
        return z

    @cached_property
    def parking_order(self):
        """ゾーンごとの待機場所の優先順（ゾーン内の棚へ平均して早く着ける順）."""
        out = []
        for cells in self.zone_shelves:
            states = np.array(cells) * 4
            mean = np.mean([self.dist[np.ix_(cells, states + d)].mean(axis=0) for d in range(4)], axis=0)
            out.append([cells[i] for i in np.argsort(mean, kind="stable")])
        return out

    def mean_cycle(self, dwell):
        """渋滞なしで1搬送にかかる平均時間（稼働率の設定に使う見積もり）."""
        sh = np.array(self.shelves)
        empty = np.mean([self.dist[np.ix_(sh, sh * 4 + d)].mean() for d in range(4)])
        st = np.array([self.nearest_station[c] for c in sh])
        out = np.mean([self.dist[st, sh * 4 + d].mean() for d in range(4)])
        back = np.mean([self.dist[sh, st * 4 + d].mean() for d in (1, 3)])
        return empty + out + back + dwell + 2

    def to_rware(self):
        return "\n".join(
            "".join(
                "g" if y * self.width + x in self.stations else "." if self.is_street(x, y) else "x"
                for x in range(self.width)
            )
            for y in range(self.height)
        )
