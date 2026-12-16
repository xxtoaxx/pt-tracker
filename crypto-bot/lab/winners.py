"""勝ってきた人の手法を機械化して検証（事前登録、開発期間〜2025、日足、配当調整済み）.
H1 Connors RSI(2): 終値>200日線 かつ RSI2<10 → 翌寄り買い、終値>5日線で翌寄り手仕舞い（2008年公表）
H2 BNF型 25日線乖離: 乖離率がその銘柄の過去250日分布で下位2.5% → 翌寄り買い、25日線回復か10日で翌寄り手仕舞い
H3 新高値ブレイク(O'Neil/Minervini型): 252日高値更新 & 終値>50>150>200日線 → 翌寄り買い、20日保有
評価: 1トレードの超過 = トレード損益 − (同銘柄の平均日次リターン×保有日数) − コスト0.1%往復。t値。2008年以前/2009年以降。
"""
import numpy as np
import pandas as pd
from lab.research3 import D, END

COST = 0.001
ETF = ["SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "GLD", "SLV", "TLT", "VNQ", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
STK = [p.stem for p in (D / "stocks").glob("*.csv") if p.stem not in ETF + ["VT", "XLC", "XLRE", "EWJ"]]


def load(s):
    x = pd.read_csv(D / "stocks" / f"{s}.csv", parse_dates=["date"]).set_index("date").loc[:END]
    return x


def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def trades(x, entry, exit_fn, maxhold):
    o, c = x.open.values, x.close.values
    ent = entry.values
    out, i, n = [], 0, len(x)
    while i < n - 2:
        if ent[i]:
            e = i + 1
            j = e
            while j < n - 1 and j - e < maxhold and not exit_fn(j):
                j += 1
            xo = min(j + 1, n - 1)
            out.append((x.index[e], o[xo] / o[e] - 1, xo - e))
            i = xo
        else:
            i += 1
    return out


def evaluate(name, univ, make):
    rows = []
    for s in univ:
        x = load(s)
        if len(x) < 400:
            continue
        mu = x.close.pct_change().mean()
        for d, r, h in make(x):
            rows.append((s, d, r - mu * h - COST, h))
    t = pd.DataFrame(rows, columns=["sym", "date", "ex", "hold"])
    res = []
    for lab_, m in (("〜2008", t.date.dt.year <= 2008), ("2009〜2025", t.date.dt.year >= 2009), ("全期間", t.date.notna())):
        e = t.ex[m]
        res.append({"手法": name, "期間": lab_, "回数": len(e), "平均超過bp": round(e.mean() * 1e4, 1),
                    "t": round(e.mean() / e.std() * np.sqrt(len(e)), 2) if len(e) > 2 else np.nan,
                    "勝率%": round((e > 0).mean() * 100, 1), "平均保有日": round(t.hold[m].mean(), 1)})
    return res


def h1(x):
    c = x.close
    ent = (c > c.rolling(200).mean()) & (rsi(c) < 10)
    s5 = c.rolling(5).mean().values
    cv = c.values
    return trades(x, ent, lambda j: cv[j] > s5[j], 30)


def h2(x):
    c = x.close
    ma = c.rolling(25).mean()
    dev = c / ma - 1
    thr = dev.rolling(250).quantile(0.025).shift(1)
    ent = dev < thr
    mav, cv = ma.values, c.values
    return trades(x, ent, lambda j: cv[j] >= mav[j], 10)


def h3(x):
    c = x.close
    m50, m150, m200 = (c.rolling(k).mean() for k in (50, 150, 200))
    ent = (c >= c.rolling(252).max()) & (c > m50) & (m50 > m150) & (m150 > m200)
    return trades(x, ent, lambda j: False, 20)


res = []
for nm, f in (("H1 RSI2", h1), ("H2 BNF乖離", h2), ("H3 新高値", h3)):
    res += evaluate(nm + " ETF", ETF, f)
    res += evaluate(nm + " 個別株", STK, f)
pd.set_option("display.width", 200)
print(pd.DataFrame(res).to_string(index=False))
