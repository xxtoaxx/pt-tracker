"""寄り最初の5分足の相対出来高で「一方向の日」を見つけられるか（9:35時点で確定＝先読みなし）.

rvol = 当日9:30足の出来高 / 前14日の9:30足出来高の平均。事前登録の閾値 2, 4。
売買（Zarattini-Aziz型の寄り付きレンジ抜けを簡略化）:
  最初の5分足が陽線なら 9:35 始値で買い、損切りはその足の安値（陰線なら逆）。引け（or 10:30）で手仕舞い。
  費用 0.02%×2。損切りは足の安値割れを確認した次の足の始値で約定（滑り込み）。
"""
import sys
import numpy as np
import pandas as pd
from datetime import time
from lab.intraday_data import fetch

C = 0.0002


def trade(o, h, l, c, tm, end):
    d = 1 if c[0] > o[0] else (-1 if c[0] < o[0] else 0)
    if d == 0:
        return 0.0
    stop = l[0] if d == 1 else h[0]
    entry = o[1]
    last = np.searchsorted(tm, end) - 1
    for i in range(1, last + 1):
        if (d == 1 and l[i] < stop) or (d == -1 and h[i] > stop):
            ex = o[i + 1] if i + 1 < len(o) else c[i]
            return d * (ex / entry - 1) - 2 * C
    return d * (c[last] / entry - 1) - 2 * C


def main(syms):
    rows = []
    for s in syms:
        d = fetch(s)
        d = d[(d.index.time >= time(9, 30)) & (d.index.time < time(16, 0))]
        days = [(k, g) for k, g in d.groupby(d.index.normalize()) if len(g) >= 70]
        fv = pd.Series({k: g.volume.iloc[0] for k, g in days})
        rv = fv / fv.shift(1).rolling(14, min_periods=10).mean()
        for k, g in days:
            if pd.isna(rv[k]):
                continue
            o, h, l, c = (g[x].to_numpy() for x in ("open", "high", "low", "close"))
            tm = np.array(g.index.time)
            mv = np.abs(np.diff(c[1:])).sum()
            rows.append({"sym": s, "day": k, "rvol": rv[k],
                         "er_rest": abs(c[-1] - o[1]) / mv if mv > 0 else 0,
                         "range": (h[1:].max() - l[1:].min()) / o[1],
                         "to1030": trade(o, h, l, c, tm, time(10, 30)),
                         "toclose": trade(o, h, l, c, tm, time(16, 0))})
    t = pd.DataFrame(rows)
    t["区分"] = pd.cut(t.rvol, [0, 2, 4, np.inf], right=False, labels=["普段(<2倍)", "2-4倍", "4倍以上"])
    t.to_csv("lab/first5_rvol.csv", index=False)
    tt = lambda x: x.mean() / x.std() * np.sqrt(len(x))
    f = lambda g: pd.Series({"日数": len(g), "その後の一方向度": g.er_rest.mean(), "その後の値幅%": g.range.mean() * 100,
                             "初動に乗る〜10:30 bp": g.to1030.mean() * 1e4, "t(10:30)": tt(g.to1030),
                             "初動に乗る〜引け bp": g.toclose.mean() * 1e4, "t(引け)": tt(g.toclose)})
    pd.set_option("display.width", 250)
    print(t.groupby("区分", observed=True).apply(f).round(2).to_string())
    print()
    print(t[t.rvol >= 2].groupby("sym").apply(f).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or "SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split())
