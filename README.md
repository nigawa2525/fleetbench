# FleetBench

搬送ロボット（AGV）の**配車**と**待機場所の決め方**を、同じ倉庫・同じ依頼列で比べるシミュレーションベンチマークです。
2026年12月に始めた個人開発で、実装には Claude Code を使用しています。

![方式別の平均待ち](results/wait_by_policy.png)

## わかったこと（学習に使っていないレイアウト3種、3,240実行）

- **効いたのは割当よりも待機場所**。空きロボットを依頼の多いエリアで待たせるだけで、平均待ちが約20%減った。割当の全体最適化は約3%で、効果はほぼ高稼働率（0.8）に限られる。
- **機械学習は、全体では強いルールに勝てなかった**。ルールB3と比べて待ちが3.6%長い。勝ったのは稼働率0.8だけ（2.7%短い）で、そのときの空走はB3より多い。
- **先読みシミュレーションには改善余地が見える**。待ちはB2より15%短い。ただし空走は約2.7倍で、需要の真の設定も使うため、そのままでは運用できない。

詳細と限界は [docs/REPORT.md](docs/REPORT.md) にあります。

## 3Dで見る（Unity）

**ブラウザで見る: https://nigawa2525.github.io/fleetbench/** （PCのブラウザ向け、読み込みは約7MB）

[![6方式の同時再生](docs/viewer.png)](https://nigawa2525.github.io/fleetbench/)

同じ依頼列を6方式がどう処理するかを並べて再生します。方式ごとに拡大して、視点の回転や拡大縮小もできます。
再生しているのは評価の先頭の seed をそのまま使った1例で、方式の優劣は上の評価の平均で判断してください。

`unity/FleetBenchViewer` を Unity 6000.7.1f1 で開き、メニューの「FleetBench」からビルドします。
再生データは `uv run python scripts/export_replay.py` で作り直せます。

## 比較した方式

| 記号 | 割当 | 空きロボットの待機場所 |
|---|---|---|
| A | 古い依頼から順に最寄りのロボット | その場で待つ |
| A+ | 同上 | 最近の依頼の偏りに比例して配分 |
| B1 | 移動時間の合計を最小化（ハンガリアン法） | その場で待つ |
| B2 | 同上 | 最近の依頼の偏りに比例して配分 |
| B3 | 同上 | 次の依頼への期待到着時間が縮む場所へ移動 |
| E | 同上 | 先読みシミュレーションを教師に学習したモデル |

## 動かし方

```sh
uv sync
uv run pytest                                              # 本体のテスト
(cd third_party/robotic-warehouse && uv run --project ../.. pytest)  # 改修した RWARE の既存テスト

uv run python scripts/generate_data.py   # 教師データ（約2分半）
uv run python scripts/train.py           # 学習とモデル選定（約1〜2分）
uv run python scripts/evaluate.py        # 評価（約3分半）
uv run python scripts/evaluate.py --teacher  # 先読みとの比較（約9分）
uv run python scripts/benchmark.py       # 速度計測（他の処理を止めて実行）
uv run python scripts/analyze.py         # 表と図
```

所要時間は Apple M3 Pro・8〜9並列での目安です。乱数の種は固定しています。

## 構成

- `src/fleetbench/` — `layout`（一方通行の倉庫と移動時間表）、`demand`（依頼の発生）、`sim`、`traffic`（移動の競合解決）、`policies`（ルール）、`ml`（教師・特徴量・推論）
- `third_party/robotic-warehouse/` — OSSの倉庫シミュレータ RWARE の改修版（[変更点](third_party/robotic-warehouse/CHANGES.md)）
- `unity/FleetBenchViewer/` — 再生ビューア（C#）。日本語フォントは Noto Sans JP（SIL Open Font License）
- `results/` — 評価の生データ（CSV）、表、図

## まだないもの

LLMエージェント、条件を入力して試せるWeb画面、実行中のシミュレータとC#の双方向通信、Isaac Sim 等の物理シミュレーションは未実装です。
