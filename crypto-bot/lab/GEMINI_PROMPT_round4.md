# Gemini への依頼（round 4: 実行型）
あなたはクオンツ研究者兼エンジニアです。このリポジトリ（crypto-bot/）で新しい売買手法を検証してください。
**必ず `lab/AGENT_PROTOCOL.md` に従うこと**（事前登録→コミット→実行、holdoutは1回、ランダム対照、試行ログ）。

## 作業
1. `lab/AGENT_PROTOCOL.md` の「否定済み」「生存中」を読む。
2. 否定済みと重複しない仮説を5つ、`lab/gemini_r4_plan.md` に事前登録してコミット。各仮説に「誰がリスクを負い誰が払うか」を1行。
3. 公開データで検証（例: bitbank公開API https://public.bitbank.cc 、Hyperliquid公開 info API、Fama-French、自分で取得できる公開データ）。コードは `lab/gemini_r4_*.py`。
4. 結果を plan に追記、`lab/extra_trials.csv` に全試行を記録、ブランチ `gemini/r4` にコミット。
5. 最後に、プロトコル5の形式で要約。合格に見えたものは「Claudeによる監査待ち」と書く（自分で採用判定しない）。

## 優先して欲しい方向
- 価格以外の構造的な需給（暗号: 清算・建玉・オプション満期 / 株: 指数入替・配当再投資・IPOロックアップ）
- 既存の生存手法の改善ではなく、独立した新しい収益源
