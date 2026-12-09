"""ガチホに勝つ取引の探索（Kenneth French Data Library、米国株 1926〜）。

パラメータは文献の定番値に固定し、最適化はしない（過剰最適化の回避）。
  - 10ヶ月SMA（Faber 2007）、200日SMA、12-1ヶ月モメンタム（Jegadeesh-Titman 1993）
  - ボラティリティ・ターゲット（Moreira-Muir 2017）: 前月の実現ボラで建玉調整、目標年率15%
  - ハロウィン効果（Bouman-Jacobsen 2002）: 11-4月保有
  - 業種モメンタム（Moskowitz-Grinblatt 1999）: 49業種の12-1ヶ月上位5業種
費用: 売買 0.1%/片道、借入金利 = T-bill + 1%/年、現金 = T-bill。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .yearly_longrun import DIR, _read_block, yearly_rule

COST = 0.001
BORROW_SPREAD = 0.01


def load():
    ff = _read_block(DIR / "F-F_Research_Data_Factors_daily.csv")
    rf, mkt = ff["RF"], ff["Mkt-RF"] + ff["RF"]
    mom = _read_block(DIR / "10_Portfolios_Prior_12_2_Daily.csv", "Average Value Weighted Returns")
    sv = _read_block(DIR / "6_Portfolios_2x3_Daily.csv", "Average Value Weighted Returns")
    bm = _read_block(DIR / "Portfolios_Formed_on_BE-ME_Daily.csv", "Average Value Weighted Returns")
    ind = _read_block(DIR / "49_Industry_Portfolios_Daily.csv", "Average Value Weighted Returns")
    return mkt, rf, mom, sv, bm, ind


def apply_weights(r: pd.Series, rf: pd.Series, w: pd.Series, cost: float = COST,
                  spread: float = BORROW_SPREAD) -> pd.Series:
    """w[t] = 足 t の間に持つ株式比率（前日までに決定済み）。"""
    w = w.reindex(r.index).ffill().fillna(0.0)
    rfa = rf.reindex(r.index).fillna(0.0)
    borrow = (w - 1).clip(lower=0)
    cashw = (1 - w).clip(lower=0)
    out = w * r + cashw * rfa - borrow * (rfa + spread / 252)
    out -= w.diff().abs().fillna(w.iloc[0]) * cost
    return out


def monthly_signal_to_daily(sig_m: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """月末に決めた値を翌月の全営業日に適用。"""
    per = idx.to_period("M")
    s = sig_m.copy()
    s.index = s.index.to_period("M") + 1
    return pd.Series(per.map(s), index=idx).astype(float)


def month_end_px(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod().resample("ME").last()


def strategies(mkt, rf, mom, sv, bm, ind) -> dict[str, pd.Series]:
    S = {}
    idx = mkt.index
    one = pd.Series(1.0, index=idx)
    for L in (1.0, 1.5, 2.0):
        S[f"BH x{L}"] = apply_weights(mkt, rf, one * L)
    # --- トレンドフィルター ---
    pxm = month_end_px(mkt)
    sma10 = monthly_signal_to_daily((pxm > pxm.rolling(10).mean()).astype(float), idx)
    pxd = (1 + mkt).cumprod()
    sma200 = (pxd > pxd.rolling(200).mean()).astype(float).shift(1)
    _, ypos, _ = yearly_rule(mkt, rf, 0.0)
    ypos = ypos.astype(float).reindex(idx)
    for L in (1.0, 1.5, 2.0):
        S[f"SMA10M x{L}"] = apply_weights(mkt, rf, sma10 * L)
        S[f"SMA200D x{L}"] = apply_weights(mkt, rf, sma200 * L)
        S[f"Yearly x{L}"] = apply_weights(mkt, rf, ypos * L)
    # --- ボラ・ターゲット（月次） ---
    vol_m = mkt.groupby(mkt.index.to_period("M")).std() * np.sqrt(252)
    vol_m.index = vol_m.index.to_timestamp("M")
    for cap in (1.0, 1.5, 2.0):
        w = monthly_signal_to_daily((0.15 / vol_m).clip(upper=cap), idx)
        S[f"VolTgt cap{cap}"] = apply_weights(mkt, rf, w)
        S[f"VolTgt+SMA10M cap{cap}"] = apply_weights(mkt, rf, w * sma10)
    # --- 季節性 ---
    winter = pd.Series(idx.month.isin([11, 12, 1, 2, 3, 4]).astype(float), index=idx)
    S["Halloween x1"] = apply_weights(mkt, rf, winter)
    S["Halloween 2x/1x"] = apply_weights(mkt, rf, winter + 1)
    # --- ファクター（ロングのみ、ポートフォリオ自体を保有） ---
    S["Momentum top10%"] = mom["Hi PRIOR"] - 0.015 / 252   # 回転売買コスト年1.5%を控除（推定）
    S["Momentum top30%"] = mom[["PRIOR 8", "PRIOR 9", "Hi PRIOR"]].mean(axis=1) - 0.008 / 252
    S["SmallValue"] = sv["SMALL HiBM"] - 0.003 / 252
    S["LargeValue"] = sv["BIG HiBM"] - 0.002 / 252
    S["Value top10%"] = bm["Hi 10"] - 0.003 / 252
    # --- 業種モメンタム ---
    S["IndustryMom top5"] = industry_momentum(ind, rf, top=5)
    # --- 組み合わせ ---
    S["Momentum top30% +SMA10M"] = apply_weights(S["Momentum top30%"].dropna(), rf, sma10)
    S["SmallValue +SMA10M x1.5"] = apply_weights(S["SmallValue"].dropna(), rf, sma10 * 1.5)
    return {k: v.dropna() for k, v in S.items()}


def industry_momentum(ind: pd.DataFrame, rf: pd.Series, top: int = 5) -> pd.Series:
    px = (1 + ind.fillna(0)).cumprod().where(ind.notna())
    pm = px.resample("ME").last()
    mom = pm.shift(1) / pm.shift(12) - 1
    out = pd.Series(np.nan, index=ind.index)
    per = ind.index.to_period("M")
    prev_w = pd.Series(0.0, index=ind.columns)
    for i in range(12, len(pm) - 1):
        m = mom.iloc[i].dropna()
        if len(m) < 20:
            continue
        pick = m.nlargest(top).index
        w = pd.Series(0.0, index=ind.columns)
        w[pick] = 1 / top
        turn = (w - prev_w).abs().sum()
        prev_w = w
        nxt = per == (pm.index[i].to_period("M") + 1)
        day = ind.loc[nxt, pick].fillna(0).mean(axis=1)
        if len(day):
            day.iloc[0] -= turn * COST
            out[nxt] = day
    return out


def stats(r: pd.Series, rf: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    ex = r - rf.reindex(r.index).fillna(0)
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1, "maxdd": (eq / eq.cummax() - 1).min(),
            "sharpe": ex.mean() / ex.std() * np.sqrt(252), "vol": r.std() * np.sqrt(252)}


PERIODS = [("1928", "2026"), ("1928", "1963"), ("1964", "1999"), ("2000", "2026"), ("2010", "2026")]


def table(S: dict[str, pd.Series], rf: pd.Series) -> pd.DataFrame:
    rows = []
    for name, r in S.items():
        row = {"strategy": name}
        for a, b in PERIODS:
            x = r[a:b]
            if len(x) < 252 * 5 or x.index[0].year > int(a) + 1:
                continue
            s = stats(x, rf)
            row[f"cagr {a}-{b}"] = s["cagr"]
            row[f"dd {a}-{b}"] = s["maxdd"]
            row[f"sh {a}-{b}"] = s["sharpe"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")
