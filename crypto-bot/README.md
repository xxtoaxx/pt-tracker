# crypto-bot — 取引スタイル検証 ＋ ペーパー取引

bitbank（国内取引所）の公開APIで BTC/JPY 等のローソク足を取得し、
複数の取引スタイルをウォークフォワード検証 → 有望なものをペーパー取引で検証する。
**APIキー不要・実発注なし。**

## 構成

| ファイル | 役割 |
|---|---|
| `bot/data.py` | bitbank 公開APIから確定足を取得し `data/` にCSVキャッシュ |
| `bot/strategies.py` | 戦略（目標ポジション比率 0〜1 を返す。ロングのみ） |
| `bot/backtest.py` | コスト込みベクトル化バックテスト・指標計算・積立(DCA) |
| `bot/validate.py` | ウォークフォワード検証、ブートストラップ検定、レポート出力 |
| `bot/paper.py` | ペーパー取引（仮想口座、状態は `paper_state/`） |
| `tests/` | 先読み防止・コスト計算・口座計算のテスト |

## 使い方

```bash
pip install -r requirements.txt
python -m pytest -q

# 1) 取引スタイルの比較検証 → reports/report.md
python -m bot.validate --timeframes 1day 4hour
python -m bot.validate --pair eth_jpy --timeframes 1day --fee 0.0012

# 2) ペーパー取引（1日1回、確定足ごとに判断）
python -m bot.paper --once                       # 既定: trend_voltarget / BTC/JPY 日足
python -m bot.paper --strategy tsmom --once      # 別口座で並行比較
python -m bot.paper --status
# 常駐させる場合
python -m bot.paper --loop --interval 600
# cron 例（毎日 09:05 JST = 日足確定直後）
# 5 0 * * * cd /path/crypto-bot && python -m bot.paper --once >> paper.log 2>&1
```

## 検証方法と前提

- シグナルは足 t の確定値のみで決定、t→t+1 のリターンに適用（先読みなし。テストで担保）
- コスト: 手数料 0.10%（bitbank BTC/JPY テイカー、2026-02-02 改定後）＋ スリッページ 0.05%（仮定）
- 学習2年でシャープ最大のパラメータを選び、続く6ヶ月だけ適用 → 窓をずらしてつなげた成績を評価
- 頑健性: コスト2倍、学習/テスト窓の変更、ETH/JPY・XRP/JPY で再検証
- 未考慮: 税金（雑所得・総合課税）、API障害、急変時の板の薄さ、最小発注単位

## 検証結果の要約（2026-12-05 実行、BTC/JPY 日足、OOS 2019-06〜2026-12）

| 戦略 | CAGR | 最大DD | Sharpe | P(SR≦ガチホ) |
|---|---|---|---|---|
| tsmom（時系列モメンタム） | +50% | -34% | 1.18 | 0.07 |
| ema_cross | +44% | -56% | 1.06 | 0.21 |
| trend_voltarget（トレンド＋ボラ調整） | +30% | -50% | 1.02 | 0.26 |
| donchian（ブレイクアウト） | +29% | -40% | 0.88 | 0.42 |
| **ガチホ（基準）** | +32% | -72% | 0.76 | - |
| 積立（毎週） | +13% | -61% | 0.51 | 0.83 |
| 逆張り（Bollinger/RSI） | -6〜+4% | -50% | ≦0.30 | ≧0.90 |
| グリッド近似 | -4% | -48% | 0.09 | 1.00 |

読み方:
1. **トレンド/モメンタム系がシャープ・最大DDでガチホを上回る**。コスト2倍・窓変更・ETHでも順位はほぼ同じ。
2. ただし**ガチホに対するシャープ優位は統計的に有意ではない**（最良の tsmom でも P=0.07）。
   確実に言えるのは「最大DDの縮小（-72% → -34〜-50%）」の方。
3. **逆張り・グリッドは BTC/ETH で一貫して劣後**（グリッド近似は P=1.00）。XRP のみ例外的に良好で、銘柄依存。
4. 4時間足でも結論は同じ。短期足にする利点は確認できず、取引回数とコストが増えるだけ。

詳細は `reports/report.md` を参照。

## 次のステップ（実発注は未実装）

1. `trend_voltarget` と `tsmom` を並行でペーパー運用（最低3〜6ヶ月）
2. ペーパー成績がバックテストの想定レンジ内に収まるか確認
3. その後に実発注モジュール（bitbank 認証API、発注失敗・部分約定・残高差異の処理）を追加

## 業種モメンタム・スクリーナー（米国セクターETF）

毎月末、11のセクターETF（XLK, XLF, XLV, XLE, XLI, XLY, XLP, XLU, XLB, XLRE, XLC）を
「過去12ヶ月リターン（直近1ヶ月を除く）」で順位付けし、上位2〜3業種を等金額で保有する。

```bash
python -m bot.sector_mom                    # 最新の確定月末で上位3業種
python -m bot.sector_mom --top 2
python -m bot.sector_mom --hold XLK XLE     # 今の保有との差分（売り/買い/継続）
python -m bot.sector_mom --backtest         # ETFでの実績（1999年〜）
```

- データ: Tiingo（無料枠は1時間あたりのリクエスト上限あり。超えたらキャッシュを使用）
- 判定日: 月末の確定値。翌月の最初の取引日に入れ替える想定
- 根拠: 100年データ検証（`bot/beat_bh.py`）で、業種の粒度・上位数を変えた9通り全てが
  1928年以降の4期間すべてでガチホを上回った（2000年以降の上乗せ 年+2〜4%pt）
- 注意: 新NISAでは入れ替えのたびに非課税枠を消費。課税口座では売却益に約20%課税

## ダッシュボード用カード（過去1年で強い業種：日本・米国）

`dashboard/sector_card.py` は「市場の温度ダッシュボード」の index.html に、業種モメンタム（12-1）の上位3業種カードを差し込む。

```bash
pip install pandas requests openpyxl
python -m dashboard.sector_card --print                       # ランキングだけ
python -m dashboard.sector_card --index /path/to/mkt-f0d094b300/index.html
python -m dashboard.sector_backtest                           # 公式データで検証
```

- 日本: NEXT FUNDS TOPIX-17業種ETF 1617〜1633（比較 1306）＝野村アセット公式の分配金再投資基準価額
- 米国: SPDR 11業種ETF（比較 SPY）＝State Street公式のNAV＋分配金履歴から分配金込み指数を計算（Tiingo調整後終値と差0.25%未満で一致を確認）
- 検証結果（コスト込み）: 日本 上位3 年率+7.8% vs TOPIX +11.9%（2009〜）、米国 +10.5% vs SPY +10.5%（2005〜）
- 既存の「💸 どの業種に向かってる？」カードの直後に入る。`<!--secmom-xx-->` で囲むので、再実行すると置き換わる
- サイトの自動更新処理の最後に1行足す想定（月1回でも毎日でも同じ結果。確定した月末だけを使う）
