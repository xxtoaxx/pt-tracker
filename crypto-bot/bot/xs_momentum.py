"""「上昇圧の強い銘柄」を事前ルールで選ぶ: クロスセクショナル・モメンタム（月次リバランス）。

各月末に、過去 L ヶ月リターン（直近 skip ヶ月を除く）が高い上位 N 銘柄を等金額で保有。
abs_filter=True なら、そのリターンが負の銘柄は持たず現金（0%）にする（絶対モメンタム）。
比較: 同じユニバースの等金額保有（毎月リバランス）、SPY。
注意: ユニバースは現在から見て選んだ銘柄なので生存者バイアスを含む。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stocks_data as sd


def monthly_closes(syms: list[str]) -> pd.DataFrame:
    data = {s: sd.load(s)["close"] for s in syms}
    px = pd.DataFrame(data).resample("ME").last()
    return px


def backtest(px: pd.DataFrame, lookback: int, skip: int, top: int, abs_filter: bool,
             cost: float, min_assets: int = 5) -> pd.Series:
    rets = px.pct_change()
    mom = px.shift(skip) / px.shift(lookback) - 1
    w_prev = pd.Series(0.0, index=px.columns)
    out = []
    for i in range(len(px) - 1):
        m = mom.iloc[i].dropna()
        if len(m) < min_assets:
            out.append(np.nan)
            continue
        pick = m.sort_values(ascending=False).head(top)
        if abs_filter:
            pick = pick[pick > 0]
        w = pd.Series(0.0, index=px.columns)
        if len(pick):
            w[pick.index] = 1.0 / top
        turnover = (w - w_prev).abs().sum()
        nxt = rets.iloc[i + 1].fillna(0.0)
        out.append(float((w * nxt).sum() - turnover * cost))
        w_prev = w * (1 + nxt)
        s = w_prev.sum()
        w_prev = w_prev / (s if s > 0 else 1) * w.sum() if s > 0 else w_prev
    return pd.Series(out, index=px.index[1:])


def equal_weight(px: pd.DataFrame, cost: float, min_assets: int = 5) -> pd.Series:
    rets = px.pct_change()
    out = []
    for i in range(len(px) - 1):
        avail = px.iloc[i].dropna().index
        if len(avail) < min_assets:
            out.append(np.nan)
            continue
        out.append(float(rets.iloc[i + 1][avail].fillna(0).mean()))
    return pd.Series(out, index=px.index[1:])


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"start": str(r.index[0].date()), "cagr": eq.iloc[-1] ** (1 / yrs) - 1,
            "sharpe": r.mean() / r.std() * np.sqrt(12),
            "maxdd": (eq / eq.cummax() - 1).min(), "years": yrs}
