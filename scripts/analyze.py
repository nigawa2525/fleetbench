"""評価結果を集計し、表と図を作る: python scripts/analyze.py"""
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": ["Hiragino Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#c8c8c8", "xtick.color": "#606060", "ytick.color": "#202020",
                     "axes.titlesize": 10, "savefig.dpi": 160, "savefig.facecolor": "white"})
BLUE, ORANGE, GRAY = "#257de0", "#e06a1b", "#b4b4b4"
LABEL = {"A_nearest": "A 最寄り", "A_nearest+rule": "A＋待機ルール", "B1_optimal": "B1 全体最適",
         "B2_optimal+rule": "B2 全体最適＋待機ルール", "B3_optimal+coverage": "B3 全体最適＋期待到着時間", "E_optimal+ml": "E 全体最適＋機械学習",
         "T_teacher": "教師（先読み・参考）"}
METRICS = ["wait_mean", "wait_p95", "empty_moves_per_delivery", "blocked_ratio"]


def load(path):
    t = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        key = (r["layout"], float(r["load"]), float(r["hot_share"]), int(r["seed"]))
        t[r["policy"]][key] = {m: float(r[m]) for m in METRICS} | {"us": r["park_us_median"]}
    return t


def compare(t, a, b, metric="wait_mean", where=lambda k: True, n_boot=4000):
    """b - a の差（平均と、基準 a に対する%）。同じ seed の条件をまとめて再抽出した95%区間."""
    by_seed = defaultdict(list)
    for k in t[a]:
        if where(k):
            by_seed[k[3]].append((t[a][k][metric], t[b][k][metric]))
    s = np.array([np.mean(v, axis=0) for v in by_seed.values()])
    rng = np.random.default_rng(0)
    m = s[rng.integers(len(s), size=(n_boot, len(s)))].mean(axis=1)
    pct = lambda x: 100 * (x[..., 1] / x[..., 0] - 1)
    lo, hi = np.percentile(pct(m), [2.5, 97.5])
    return {"base": float(s[:, 0].mean()), "new": float(s[:, 1].mean()),
            "pct": float(pct(s.mean(axis=0))), "lo": float(lo), "hi": float(hi)}


def fmt(c):
    return f"{c['pct']:+.1f}% [{c['lo']:+.1f}, {c['hi']:+.1f}]"


def mean(t, p, m, where=lambda k: True):
    return float(np.mean([v[m] for k, v in t[p].items() if where(k)]))


if __name__ == "__main__":
    t = load("results/evaluation.csv")
    loads = sorted({k[1] for k in t["A_nearest"]})
    hots = sorted({k[2] for k in t["A_nearest"]})
    layouts = list(dict.fromkeys(k[0] for k in t["A_nearest"]))
    md = ["## 全条件の平均（未知レイアウト3種）", "",
          "| 方式 | 平均待ち | 95%点の待ち | 1搬送あたり空走 | 進めなかった割合 | Aに対する平均待ちの差 [95%区間] |", "|---|---|---|---|---|---|"]
    for p in t:
        md.append(f"| {LABEL[p]} | {mean(t, p, 'wait_mean'):.1f} | {mean(t, p, 'wait_p95'):.1f} | "
                  f"{mean(t, p, 'empty_moves_per_delivery'):.1f} | {100 * mean(t, p, 'blocked_ratio'):.1f}% | "
                  f"{'基準' if p == 'A_nearest' else fmt(compare(t, 'A_nearest', p))} |")
    pairs = [("割当の改善", "A_nearest", "B1_optimal"), ("待機ルールの追加", "B1_optimal", "B2_optimal+rule"),
             ("待機ルールの強化", "B2_optimal+rule", "B3_optimal+coverage"),
             ("B3を機械学習に置換", "B3_optimal+coverage", "E_optimal+ml")]
    groups = [("全体", lambda k: True)]
    groups += [(f"稼働率 {l:.1f}", lambda k, l=l: k[1] == l) for l in loads]
    groups += [(f"偏り {h:.1f}", lambda k, h=h: k[2] == h) for h in hots]
    groups += [(f"配置 {y}", lambda k, y=y: k[0] == y) for y in layouts]
    md += ["", "## 効果の切り分け（平均待ちの変化、負が改善）", "",
           "| 条件 | " + " | ".join(p[0] for p in pairs) + " |", "|---|---|---|---|---|"]
    for g, w in groups:
        md.append(f"| {g} | " + " | ".join(fmt(compare(t, a, b, where=w)) for _, a, b in pairs) + " |")
    md += [""] + [f"- {LABEL[a]} → {LABEL[b]}: 待ち {fmt(compare(t, a, b))}、空走 {fmt(compare(t, a, b, 'empty_moves_per_delivery'))}"
                  for a, b in (("B2_optimal+rule", "E_optimal+ml"), ("B3_optimal+coverage", "E_optimal+ml"))]
    us = {p: np.median([float(v["us"]) for v in t[p].values() if v["us"]]) for p in ("B2_optimal+rule", "B3_optimal+coverage", "E_optimal+ml")}
    if os.path.exists("results/teacher.csv"):
        tt = load("results/teacher.csv")
        us["T_teacher"] = np.median([float(v["us"]) for v in tt["T_teacher"].values() if v["us"]])
        md += ["", "## 教師（先読み）との比較（1レイアウト・1,200ステップ）", "",
               "| 方式 | 平均待ち | 1搬送あたり空走 | B2に対する平均待ちの差 [95%区間] |", "|---|---|---|---|"]
        for p in tt:
            md.append(f"| {LABEL[p]} | {mean(tt, p, 'wait_mean'):.1f} | {mean(tt, p, 'empty_moves_per_delivery'):.1f} | "
                      f"{'基準' if p == 'B2_optimal+rule' else fmt(compare(tt, 'B2_optimal+rule', p))} |")
    md += ["", "## 待機場所の判断1回の時間（中央値、8並列で実行中の値）", ""]
    md += [f"- {LABEL[p]}: {v / 1000:.3f} ms" for p, v in us.items()]
    open("results/tables.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    fig, axes = plt.subplots(1, len(loads), figsize=(9.6, 3), sharex=True, sharey=True)
    for ax, l in zip(axes, loads):
        v = [mean(t, p, "wait_mean", lambda k: k[1] == l) for p in t]
        ax.barh(range(len(v)), v, height=0.55, color=[ORANGE if "ml" in p else BLUE if p != "A_nearest" else GRAY for p in t])
        for i, x in enumerate(v):
            ax.text(x + 0.4, i, f"{x:.1f}", va="center", color="#202020")
        ax.set_title(f"稼働率 {l:.1f}", loc="left")
        ax.set_yticks(range(len(v)), [LABEL[p] for p in t])
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.margins(x=0.15)
    axes[0].invert_yaxis()
    fig.suptitle("依頼から棚を持ち上げるまでの平均待ち（ステップ、短いほど良い）", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/wait_by_policy.png")

    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 3.4), sharey=True, sharex=True)
    for ax, (title, a, b) in zip(axes, pairs):
        for i, (g, w) in enumerate(groups):
            c = compare(t, a, b, where=w)
            col = ORANGE if "ml" in b else BLUE
            ax.plot([c["lo"], c["hi"]], [i, i], color=col, lw=2, solid_capstyle="round")
            ax.plot(c["pct"], i, "o", color=col, ms=4)
        ax.axvline(0, color="#808080", lw=1)
        ax.grid(axis="x", color="#ececec")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
        ax.set_yticks(range(len(groups)), [g for g, _ in groups])
        ax.tick_params(length=0)
        ax.set_xlabel("平均待ちの変化（%）")
    axes[0].invert_yaxis()
    fig.suptitle("改善の内訳（左ほど改善、線は95%区間）", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/effect_breakdown.png")

    if os.path.exists("results/benchmark.json"):
        rows = json.load(open("results/benchmark.json"))["rows"]
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for key, lab, col in (("rware_networkx", "RWARE（元の競合解決）", GRAY), ("rware_fast", "RWARE（高速化後）", BLUE),
                              ("ml_decision", "機械学習の判断1回", ORANGE)):
            ax.plot([r["robots"] for r in rows], [r[key] / 1000 for r in rows], "-o", color=col, lw=2, ms=6, label=lab)
        ax.set(xlabel="ロボット台数", yscale="log")
        ax.set_title("移動1ステップ・判断1回の処理時間（中央値ms、対数目盛）", loc="left")
        ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
        ax.minorticks_off()
        ax.set_xticks([r["robots"] for r in rows])
        ax.grid(axis="y", color="#ececec")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig("results/benchmark.png")
