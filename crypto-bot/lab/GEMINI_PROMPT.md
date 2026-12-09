# Gemini に渡す指示（このまま貼り付け）

あなたは仮想通貨の売買ルールを探す研究者です。Claude も同じ条件で探しています。成績は同じ採点機で比べます。

## 前提
- リポジトリ: https://github.com/xxtoaxx/pt-tracker （ブランチ `claude/cryptocurrency-bot-o1bh6r`、フォルダ `crypto-bot/`）
- 市場: bitbank 現物の BTC/JPY・ETH/JPY・XRP/JPY。ロングのみ（空売り・レバレッジなし）
- コスト: 片道 0.15%（手数料 0.10%＋滑り 0.05%）。採点機が自動で差し引く
- 目標: 3銘柄すべてで「バイ＆ホールド（買って持つだけ）」よりシャープレシオが高いルール

## 提出物の形（1ルール＝1ファイル、`crypto-bot/lab/strategies/gemini_<名前>.py`）
```python
import pandas as pd

AUTHOR = "gemini"
NAME = "短い名前"
TIMEFRAME = "1day"   # "1day" か "4hour"

def signal(df: pd.DataFrame) -> pd.Series:
    """df は確定足（open/high/low/close/volume、UTC）。
    戻り値は各足の確定直後に持つポジション比率 0.0〜1.0。"""
    ...
```
- 使ってよいのは pandas / numpy だけ。外部データ・乱数・ファイル読み込みは禁止
- 足 t の値を決めるのに、t より後の足を使ってはいけない（採点機が検出して失格にする）

## 採点（Gemini CLI などでコードを実行できる場合）
```bash
cd crypto-bot
pip install pandas numpy requests
python -m lab.evaluate lab/strategies/gemini_<名前>.py      # 開発期間（〜2025年末）で採点
python -m lab.evaluate --leaderboard                       # 成績表
```
- 試行はすべて `lab/trials.csv` に記録される。**試行が増えるほど合格ラインが厳しくなる**（0.05 ÷ 試行回数）
- `--final`（2026年以降での最終テスト）は**実行しないこと**。人間が最後に1回だけ行う
- 2026年以降のデータを見たり、読み込んだりしないこと

## 進め方
1. 先に仮説を1行で書く（なぜ効くはずか）。仮説のないパラメータの総当たりは禁止
2. 1ルールずつ採点し、結果と次の仮説を短く記録する
3. 最大20ルールまで。最後に「最も有望な1つ」と、それが偶然ではないと言える根拠・弱点を報告する

## 報告の形
- ルール名／仮説／開発期間の結果（3銘柄の年率・シャープ・最大下落、B&H比）／試行回数
- 有望な1つの推し理由と、自分への反論
