"""ETF・金: ただ持つ vs 12か月ルール(R2) と、公開済みの資産ローテーション2種（調整後終値、開発期間〜2025、切替コスト0.1%）.
A: 各ETFに R2 を単体適用
B: 均等(SPY/EFA/GLD/TLT/VNQ) 各資産R2（Faber GTAA型）
C: デュアルモメンタム: SPY/EFA/GLD/TLT から12か月リターン最大を1つ、それが金利未満なら現金（Antonacci型）
"""
import numpy as np
import pandas as pd
from lab.research3 import ff, stock

C = 0.001
rf_d = ff("F-F_Research_Data_Factors_daily.csv").rf
rfm = (1 + rf_d).resample("ME").prod() - 1


def mret(sym):
    return stock(sym).resample("ME").last()


def stats(x, name):
    x = x.dropna()
    f = rfm.reindex(x.index).fillna(0)
    w = (1 + x).cumprod()
    return {"対象": name, "期間": f"{x.index[0]:%Y}-{x.index[-1]:%Y}",
            "年率%": round((w.iloc[-1] ** (12 / len(x)) - 1) * 100, 2),
            "シャープ": round((x - f).mean() / (x - f).std() * np.sqrt(12), 2),
            "最大下落%": round((w / w.cummax() - 1).min() * 100, 1)}


def r2(m):
    sig = ((m / m.shift(12) - 1) > rfm.rolling(12).sum().reindex(m.index)).astype(float)
    p = sig.shift(1)
    rm = m.pct_change()
    return (p * rm + (1 - p) * rfm.reindex(m.index) - p.diff().abs().fillna(0) * C).iloc[13:], rm.iloc[13:]


rows = []
for s in ["SPY", "QQQ", "VT", "EFA", "EEM", "IWM", "GLD", "SLV", "TLT", "VNQ"]:
    m = mret(s)
    x, bh = r2(m)
    rows.append(stats(bh, f"{s} ただ持つ"))
    rows.append(stats(x, f"{s} R2"))

syms = ["SPY", "EFA", "GLD", "TLT", "VNQ"]
M = pd.concat({s: mret(s) for s in syms}, axis=1).dropna()
R = M.pct_change()
start = M.index[13]
bh = R.mean(axis=1).loc[start:]
rows.append(stats(bh, "均等5資産 ただ持つ(月次リバランス)"))
rows.append(stats(pd.concat({s: r2(M[s])[0] for s in syms}, axis=1).loc[start:].mean(axis=1), "B 均等5資産 各R2"))
rows.append(stats(R[["SPY", "GLD", "TLT"]].mean(axis=1).loc[start:], "SPY/GLD/TLT 均等 ただ持つ"))

d4 = ["SPY", "EFA", "GLD", "TLT"]
mom = (M[d4] / M[d4].shift(12) - 1).fillna(-9)
rf12 = rfm.rolling(12).sum().reindex(M.index)
pick = mom.idxmax(axis=1).where(mom.max(axis=1) > rf12, "CASH")
held = pick.shift(1)
out = []
for t in M.index[13:]:
    h = held.loc[t]
    r = rfm.get(t, 0) if h == "CASH" else R.loc[t, h]
    prev = held.shift(1).loc[t]
    out.append(r - (C if h != prev else 0))
rows.append(stats(pd.Series(out, index=M.index[13:]), "C デュアルモメンタム"))

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
