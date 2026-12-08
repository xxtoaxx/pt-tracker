"""年足ルールの超長期検証（Kenneth French Data Library の日次リターン）。

ルール（書籍の手法を機械化）:
  * 日次終値が「前年の最高値（終値ベース）」を上回ったら買い（その日の終値で約定）
  * 日次終値が「前年の最安値（終値ベース）」を下回ったら売り（その日の終値で約定）
  * 売っている間の現金は米国短期国債(T-bill)の金利で運用
データ: 配当込みトータルリターン指数を日次リターンから作成（OHLCが無いため高安値は終値ベース）
  - 米国株全体  1926-07〜
  - 49業種（時価総額加重）1926-07〜  …「結果として上がらなかった資産」を含む
  - 日本株・欧州株（米ドル建て）1990-07〜 … 日本はバブル崩壊後の長期低迷期を含む
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent.parent / "data" / "ff"
COST = 0.001  # 片道（インデックスファンドの売買コスト・スプレッド想定）


def _read_block(path: Path, header_contains: str | None = None) -> pd.DataFrame:
    lines = path.read_text(errors="ignore").splitlines()
    start = 0
    if header_contains:
        start = next(i for i, l in enumerate(lines) if header_contains in l) + 1
    # ヘッダ行（カンマ始まり）を探す
    while not lines[start].lstrip().startswith(","):
        start += 1
    cols = [c.strip() for c in lines[start].split(",")][1:]
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if not parts[0].isdigit() or len(parts[0]) != 8:
            break
        rows.append(parts)
    df = pd.DataFrame(rows).set_index(0)
    df.columns = cols
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.astype(float).replace([-99.99, -999.0], np.nan) / 100
    return df


def load() -> tuple[dict[str, pd.Series], pd.Series]:
    ff = _read_block(DIR / "F-F_Research_Data_Factors_daily.csv")
    rf = ff["RF"]
    assets = {"US_Market": ff["Mkt-RF"] + ff["RF"]}
    for name, f in (("Japan_USD", "Japan_3_Factors_Daily.csv"),
                    ("Europe_USD", "Europe_3_Factors_Daily.csv")):
        x = _read_block(DIR / f)
        assets[name] = x["Mkt-RF"] + x["RF"]
    ind = _read_block(DIR / "49_Industry_Portfolios_Daily.csv", "Average Value Weighted Returns")
    for c in ind.columns:
        assets[f"ind_{c}"] = ind[c]
    return {k: v.dropna() for k, v in assets.items()}, rf


def yearly_rule(ret: pd.Series, rf: pd.Series, cost: float = COST):
    px = (1 + ret).cumprod()
    yr = px.index.year
    ymax = px.groupby(yr).max()
    ymin = px.groupby(yr).min()
    prev_max = pd.Series(yr, index=px.index).map(ymax.shift(1))
    prev_min = pd.Series(yr, index=px.index).map(ymin.shift(1))
    rfa = rf.reindex(px.index).fillna(0.0).to_numpy()
    r = ret.to_numpy()
    p, hi, lo = px.to_numpy(), prev_max.to_numpy(), prev_min.to_numpy()
    n = len(p)
    out = np.zeros(n)
    inpos = np.zeros(n, bool)
    pos = False
    trades, entry = [], None
    for t in range(n):
        # 今日のリターンは「昨日の終値時点の建玉」で決まる
        out[t] = r[t] if pos else rfa[t]
        inpos[t] = pos
        if np.isnan(hi[t]):
            continue
        if not pos and p[t] > hi[t]:
            pos, entry = True, p[t]
            out[t] -= cost
        elif pos and p[t] < lo[t]:
            pos = False
            out[t] -= cost
            trades.append((px.index[t], p[t] / entry - 1))
    s = pd.Series(out, index=px.index)
    return s, pd.Series(inpos, index=px.index), trades


def stats(r: pd.Series, rf: pd.Series | None = None) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    ex = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1, "maxdd": (eq / eq.cummax() - 1).min(),
            "sharpe": ex.mean() / ex.std() * np.sqrt(252), "years": yrs}


def dca(r: pd.Series, inpos: pd.Series | None, rf: pd.Series) -> dict:
    """毎月同額積立。inpos が与えられれば、売り期間の積立金は現金(T-bill)で待機。"""
    rfa = rf.reindex(r.index).fillna(0.0).to_numpy()
    month_start = ~r.index.to_period("M").duplicated()
    stock, cash, paid = 0.0, 0.0, 0.0
    vals = []
    for t, (ri, rfi, ms) in enumerate(zip(r.to_numpy(), rfa, month_start)):
        on = inpos is None or bool(inpos.iloc[t])
        if on:
            stock, cash = stock + cash, 0.0
        else:
            stock, cash = 0.0, cash + stock
        stock *= 1 + ri
        cash *= 1 + rfi
        if ms:
            paid += 1.0
            if on:
                stock += 1.0
            else:
                cash += 1.0
        vals.append((stock + cash) / paid)
    v = pd.Series(vals, index=r.index)
    return {"multiple": float(v.iloc[-1]), "worst_vs_paid": float(v.min())}
