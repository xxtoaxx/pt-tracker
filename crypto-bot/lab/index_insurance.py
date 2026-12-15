"""指数の持ち方: ただ持つ vs 下落回避ルール（月末判定、翌月保有、外れたら短期金利）.
R1: 月末終値が10か月平均より上なら保有（Faber 2007）  R2: 過去12か月リターンが金利より上なら保有
コスト: 切替1回 0.1%。データ: 米国 French 1926-2025、日本 French(USD) 1990-2025、SPY実ETF 1993-2025。
"""
import numpy as np
import pandas as pd
from lab.research3 import ff, stock

C = 0.001


def run(r, rf, name):
    idx = (1 + r).cumprod()
    m = idx.resample("ME").last()
    rfm = (1 + rf).resample("ME").prod() - 1
    rm = m.pct_change()
    sig1 = (m > m.rolling(10).mean()).astype(float)
    sig2 = ((m / m.shift(12) - 1) > rfm.rolling(12).sum()).astype(float)
    out = {}
    for k, s in (("ただ持つ", None), ("R1 10か月平均", sig1), ("R2 12か月モメンタム", sig2)):
        if s is None:
            x = rm
        else:
            p = s.shift(1)
            x = p * rm + (1 - p) * rfm - p.diff().abs().fillna(0) * C
        x = x.dropna().iloc[12:]
        f = rfm.reindex(x.index)
        w = (1 + x).cumprod()
        out[k] = {"年率%": ((w.iloc[-1]) ** (12 / len(x)) - 1) * 100,
                  "シャープ": (x - f).mean() / (x - f).std() * np.sqrt(12),
                  "最大下落%": (w / w.cummax() - 1).min() * 100,
                  "最悪の年%": x.groupby(x.index.year).apply(lambda v: (1 + v).prod() - 1).min() * 100}
    return pd.DataFrame(out).T.round(2).assign(対象=name)


us = ff("F-F_Research_Data_Factors_daily.csv")
jp = ff("Japan_3_Factors_Daily.csv")
spy = stock("SPY").pct_change().dropna()
res = [run(us.ret.loc[a:b], us.rf.loc[a:b], f"米国 {a}-{b}") for a, b in
       (("1926", "2025"), ("1926", "1959"), ("1960", "1992"), ("1993", "2025"), ("2010", "2025"))]
res.append(run(jp.ret, jp.rf, "日本 1990-2025 (USD)"))
res.append(run(spy, us.rf.reindex(spy.index).fillna(0), "SPY実ETF 1993-2025"))
pd.set_option("display.width", 200)
print(pd.concat(res).to_string())
