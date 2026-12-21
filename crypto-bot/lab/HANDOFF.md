# 引き継ぎメモ（2026-12-21 クラウドセッション → ローカルセッション）
ブランチ: claude/cryptocurrency-bot-o1bh6r / 作業ディレクトリ: crypto-bot/
## まず読む
- lab/AGENT_PROTOCOL.md … 検証ルール（事前登録→実行、holdout1回、ランダム対照、試行ログ）
- lab/extra_trials.csv … 累計試行（約270）
- lab/site/registry.py … 採用/不合格の一覧（lab.html の元）
## 生存中
1. TOPIX夜間保有（1306/1348交互）… lab/jp_overnight_ops.py
2. 暗号主要4hブレイク ロングのみ（N120, SL1ATR, trail2ATR, max42本）… lab/hl_rules.py, lab/bo_*.py（弱い: HL12銘柄 t1.42）
3. ストップ高張り付き翌日の寄り空売り（貸借, 20日代金≥1億, ギャップ≥10%）… lab/stophigh_oos_plan.md
   - 開発: 234件 +2.22% t3.51（※391件は誤記, 訂正済み）。OOS未判定 → J-Quants Light(2021-24) か新データ待ち
## 未完了
- Gemini Deep Research 3本（株/暗号/FX）の結果の仕分け → 事前登録 → 検証
- 空売り残高報告の日次蓄積: python lab/jpx_short_collect.py（JPXは約1か月で消える。毎日実行）
- J-Quants Light 契約するか（ユーザー判断待ち）
## ローカル環境で必要なもの
- pip: pandas numpy requests jpholiday xlrd openpyxl
- J-Quants APIキー: クラウドではプロキシが x-api-key を注入していた。ローカルでは環境変数等で渡すよう lab/jquants.py の要修正
- data/ は大半が .gitignore（data/jq, data/hl, data/histdata 等）→ 各 fetch スクリプトで再取得
