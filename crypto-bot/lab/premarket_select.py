"""寄り前に分かる情報で「一方向に動きそうな日」を選べるか（事前登録した5条件のみ）.

使う情報（すべて当日9:30の寄り付き時点で確定）:
  gap   = 当日始値 / 前日終値 - 1
  atr   = 前20日の (高値-安値)/終値 の平均
  pvol  = 前日出来高 / その前20日平均
  spyg  = SPY の同日ギャップ（米国市場全体の地合い）
検証1: 条件の日は本当に一方向か（効率比 ER = |終値-始値| / Σ|5分足の変化|）
検証2: その日だけ前足ドテン（約定は次の足の始値）
"""
import sys
import numpy as np
import pandas as pd
from datetime import time
from lab.intraday_data import fetch

COSTS = (0.0, 0.0002)


def daily_feats(sym):
    d = fetch(sym)
    d = d[(d.index.time >= time(9, 30)) & (d.index.time < time(16, 0))]
    g = d.groupby(d.index.normalize())
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(),
                      "c": g.close.last(), "v": g.volume.sum(), "n": g.size()})
    D["gap"] = D.o / D.c.shift() - 1
    D["atr"] = ((D.h - D.l) / D.c).shift().rolling(20).mean()
    D["pvol"] = D.v.shift() / D.v.shift(2).rolling(20).mean()
    D["gz"] = D.gap.abs() / D.atr
    return d, D


def er_day(g):
    c = g.close.to_numpy()
    mv = np.abs(np.diff(np.r_[g.open.iloc[0], c])).sum()
    return abs(c[-1] - g.open.iloc[0]) / mv if mv > 0 else 0


def pnl_late(o, h, l, c, act, lo, so, cost):
    """前足高値超え→買い／安値割れ→売り。確認した足の次の足の始値で約定."""
    eq, pos, px, pend, fills = 1.0, 0, o[0], None, 0
    for i in range(1, len(o)):
        eq *= 1 + pos * (o[i] / px - 1); px = o[i]
        if pend is not None and act[i] and pend != pos:
            eq *= 1 - cost * abs(pend - pos); fills += abs(pend - pos); pos = pend
        pend = None
        if not act[i]:
            if pos:
                eq *= 1 - cost; fills += 1; pos = 0
            px = c[i]; continue
        up, dn = h[i] > h[i - 1], l[i] < l[i - 1]
        if up and dn:
            up, dn = c[i] >= o[i], c[i] < o[i]
        if up:
            pend = 1 if lo else 0
        elif dn:
            pend = -1 if so else 0
        eq *= 1 + pos * (c[i] / px - 1); px = c[i]
    if pos:
        eq *= 1 - cost; fills += 1
    return eq - 1


def main(syms):
    _, S = daily_feats("SPY")
    rows = []
    for s in syms:
        d, D = daily_feats(s)
        D["spyg"] = S.gap.reindex(D.index)
        for day, g in d.groupby(d.index.normalize()):
            if len(g) < 70 or pd.isna(D.at[day, "atr"]) or pd.isna(D.at[day, "pvol"]):
                continue
            f = D.loc[day]
            o, h, l, c = (g[x].to_numpy() for x in ("open", "high", "low", "close"))
            tm = np.array(g.index.time)
            early = (tm >= time(9, 35)) & (tm < time(10, 30))
            allday = tm >= time(9, 35)
            gapday = f.gz >= 0.5
            up = f.gap > 0
            same = np.sign(f.gap) == np.sign(f.spyg) and abs(f.spyg) >= 0.002
            conds = {
                "基準 全日・〜10:30": (True, early, True, True),
                "A ギャップ日・〜10:30": (gapday, early, True, True),
                "B ギャップ日・終日": (gapday, allday, True, True),
                "C ギャップ日・ギャップ方向のみ・〜10:30": (gapday, early, up, not up),
                "D 前日出来高2倍・〜10:30": (f.pvol >= 2, early, True, True),
                "E ギャップ×地合い同方向・ギャップ方向のみ・終日": (gapday and same, allday, up, not up),
            }
            er = er_day(g)
            for k, (sel, act, lo, so) in conds.items():
                if not sel:
                    continue
                r = {"sym": s, "day": day, "cond": k, "er": er,
                     "oc_atr": abs(c[-1] / o[0] - 1) / f.atr}
                for cost in COSTS:
                    r[f"pnl{cost}"] = pnl_late(o, h, l, c, act, lo, so, cost)
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv("lab/premarket_select.csv", index=False)

    def agg(g):
        out = {"日数": len(g), "一方向度ER": g.er.mean(), "日中値幅/ATR": g.oc_atr.mean()}
        for cost in COSTS:
            x = g[f"pnl{cost}"]
            out[f"bp(費用{cost*1e4:.0f}bp)"] = x.mean() * 1e4
            out[f"t(費用{cost*1e4:.0f}bp)"] = x.mean() / x.std() * np.sqrt(len(x)) if x.std() > 0 else 0
        return pd.Series(out)
    pd.set_option("display.width", 250)
    print("== 全銘柄合算 ==")
    print(t.groupby("cond").apply(agg).round(3).to_string())
    print("\n== 銘柄別 t値(費用2bp) ==")
    print(t.groupby(["cond", "sym"]).apply(agg)["t(費用2bp)"].unstack().round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or "SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split())
