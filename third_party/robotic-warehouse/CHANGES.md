# RWARE からの変更点

元: https://github.com/semitable/robotic-warehouse コミット `96fbc64`（MIT License、`LICENSE` 参照）

## 不具合の修正
1. **画像観測の x と y の取り違え**: `AGENT_DIRECTION` と `AGENT_LOAD` のレイヤーが `layer[x, y]` に書かれていた（他のレイヤーは `layer[y, x]`）。縦長の倉庫では `IndexError`、それ以外でも誤った位置に印がつく。`_make_img_obs` と `get_global_image` の両方、計4か所。回帰テストは `tests/test_rware_parity.py`（リポジトリ直下）。
2. **テストが収集段階で失敗**: `parametrize("time_limit,", ...)` の余分なカンマにより、現行の pytest では `test_env.py` 全体が実行できなかった。

## 機能追加（既定の動作は変えていない）
- `replenish_requests=False`: 納品後に依頼を自動補充せず、外部から需要を与えられる。
- `move_resolver`: 移動の競合解決を差し替えられる。元の networkx の処理は `_resolve_moves_networkx` に切り出した。
- `info["blocked_moves"]`: 前進しようとして進めなかった累計回数。
