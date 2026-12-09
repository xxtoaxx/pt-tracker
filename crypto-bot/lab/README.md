# 手法ラボ（Claude vs Gemini）

同じデータ・同じコスト・同じ採点機で、売買ルールを探して比べる。

- 採点機: `python -m lab.evaluate <戦略ファイル>`（ルールは evaluate.py 冒頭）
- 成績表: `python -m lab.evaluate --leaderboard`
- Gemini への指示文: `GEMINI_PROMPT.md`
- 開発期間 〜2025-12-31 ／ 最終テスト 2026-01-01〜（`--final`、同じ中身で1回だけ）
- 全試行は `trials.csv`、最終テストは `finals.csv` に追記（消さないこと）
