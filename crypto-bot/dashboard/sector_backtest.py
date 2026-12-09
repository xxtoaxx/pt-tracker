"""公式データで業種モメンタム（12-1、上位N、毎月入れ替え）を検証する。

python -m dashboard.sector_backtest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import official_data as od
from .sector_card import REGIONS, month_end


def run(pm: pd.DataFrame, sectors: list[str], bench: str, top: int, cost: float):
    """月末に12-1で上位topを選び、翌月を等金額で保有。cost は売買した金額に対する片道コスト。"""
    mom = pm.shift(1) / pm.shift(12) - 1
    ret = pm.pct_change()
    out, prev, turn = [], set(), []
    for i in range(12, len(pm) - 1):
        m = mom[sectors].iloc[i].dropna()
        if len(m) < top + 3:
            continue
        pick = set(m.sort_values(ascending=False).index[:top])
        tr = len(pick - prev) / top if prev else 1.0
        r = ret[list(pick)].iloc[i + 1].mean() - 2 * cost * tr
        out.append((pm.index[i + 1], r, ret[bench].iloc[i + 1]))
        turn.append(tr)
        prev = pick
    df = pd.DataFrame(out, columns=["date", "strat", "bench"]).set_index("date")
    return df, float(np.mean(turn))


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"年率": eq.iloc[-1] ** (1 / yrs) - 1,
            "最大下落": (eq / eq.cummax() - 1).min(),
            "SR": r.mean() / r.std() * np.sqrt(12)}


def main() -> None:
    for key, reg in REGIONS.items():
        daily, _ = od.load(key, list(reg.sectors) + [reg.bench])
        pm = month_end(daily)
        for top in (2, 3):
            df, turn = run(pm, list(reg.sectors), reg.bench, top, cost=0.002 if key == "jp" else 0.0005)
            for lab, part in [("全期間", df), ("2015〜", df[df.index >= "2015"])]:
                s, b = stats(part["strat"]), stats(part["bench"])
                win = (part["strat"].groupby(part.index.year).apply(lambda x: (1 + x).prod()) >
                       part["bench"].groupby(part.index.year).apply(lambda x: (1 + x).prod())).mean()
                print(f"{key} top{top} {lab} {part.index[0]:%Y-%m}〜{part.index[-1]:%Y-%m} "
                      f"戦略 年率{s['年率']:+.1%} DD{s['最大下落']:.0%} SR{s['SR']:.2f} | "
                      f"指数 年率{b['年率']:+.1%} DD{b['最大下落']:.0%} SR{b['SR']:.2f} | "
                      f"勝ち年{win:.0%} 月入替率{turn:.0%}")


if __name__ == "__main__":
    main()
