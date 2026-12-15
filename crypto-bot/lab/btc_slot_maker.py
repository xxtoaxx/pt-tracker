"""H6 追検証: BTC 20:00-24:00 UTC 保有を指値（メイカー0%）で実行したら残るか.

bitbank 手数料（2026-02-02改定）: Maker 0% / Taker 0.1%。
買い: 20:00 の始値に指値。最初の1時間で安値が指値を1ティック分(0.01%)下回れば約定、未約定ならその日は見送り。
売り: 24:00(=翌00:00) の始値に指値。最初の1時間で高値が0.01%上回れば約定、未約定ならその1時間の終値で成行(0.1%)。
データ: Tiingo BTC/USD 1時間足 2018-2025（取引所横断）。比較: 成行往復、何もしない。
"""
import numpy as np
import pandas as pd

TK = 0.001
d = pd.read_csv("data/tiingo_crypto/btcusd_1h.csv", parse_dates=["date"]).set_index("date")
d = d.loc[:"2025-12-31"]
rows = []
for day, g in d.groupby(d.index.normalize()):
    nxt = d.loc[day + pd.Timedelta(hours=24): day + pd.Timedelta(hours=24, minutes=59)]
    e = g[g.index.hour == 20]
    if e.empty or nxt.empty or len(g[g.index.hour >= 20]) < 4:
        continue
    e = e.iloc[0]; x = nxt.iloc[0]
    buy = e.open
    mk_r = taker_r = np.nan
    taker_r = x.open / buy - 1 - 2 * TK
    if e.low <= buy * 0.9999:
        if x.high >= x.open * 1.0001:
            mk_r = x.open / buy - 1
        else:
            mk_r = x.close / buy - 1 - TK
    rows.append({"day": day, "raw": x.open / buy - 1, "taker": taker_r, "maker": mk_r})
t = pd.DataFrame(rows).set_index("day")
tt = lambda s: s.mean() / s.std() * np.sqrt(len(s))
for nm, a, b in (("2018-2021前半", "2018", "2021-06"), ("2021後半-2025", "2021-07", "2025")):
    s = t.loc[a:b]
    m = s.maker.dropna()
    print(f"{nm}: 素の値動き {s.raw.mean()*1e4:5.1f}bp(t={tt(s.raw):.2f})  成行往復 {s.taker.mean()*1e4:6.1f}bp  "
          f"指値: 約定率 {len(m)/len(s)*100:4.1f}%  約定日の平均 {m.mean()*1e4:5.1f}bp(t={tt(m):.2f})  "
          f"見送った日の素の値動き {s.raw[s.maker.isna()].mean()*1e4:5.1f}bp")
m = t.maker.fillna(0)
print("指値版 年別 合計%:", " ".join(f"{y}:{v*100:+.1f}" for y, v in m.groupby(m.index.year).sum().items()))
print("指値版 年率シャープ(日次, 365日):", round(m.mean() / m.std() * np.sqrt(365), 2))
