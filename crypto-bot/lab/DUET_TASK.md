# Duet への検証依頼
GitHub リポジトリ xxtoaxx/pt-tracker のブランチ claude/cryptocurrency-bot-o1bh6r の crypto-bot/ で作業。
1. crypto-bot/lab/AGENT_PROTOCOL.md を読み、厳守する（事前登録→コミット→実行、holdout 1回、ランダム対照、重複t禁止、全試行を lab/extra_trials.csv に記録）。
2. 依頼された仮説ごとに lab/duet_<名前>_plan.md を書いてコミットしてから検証コード lab/duet_<名前>.py を実行。
3. データは公開APIのみ（bitbank public.bitbank.cc、Hyperliquid api.hyperliquid.xyz info、Fama-French）。取得できなければその旨記録して中止。
4. 結果は plan に追記し、ブランチ duet/r1 に push。合格に見えても「Claude監査待ち」と書く。
5. 報告: 仮説ごとに 件数・平均・t（dev/holdout）・ランダム対照との差・弱点。
