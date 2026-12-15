"""材料日（大きな窓）の寄り付き直後は一方向か.

材料日の代わり: |ギャップ| / 前20日平均値幅 = gz。事前登録の閾値 1.0（強い材料）, 2.0（決算級の驚き）。
比較: 普段の日（gz<0.5）。
測るもの（すべて9:30〜10:00、ギャップ方向を+とする）:
  ret15 / ret30 : 寄り付き→9:45 / 10:00 の動き（窓の方向に進めば+）
  er30          : 9:30〜10:00 の一方向度
  drive         : 最初の5分足の向きに 9:35 始値で乗り 10:00 で手仕舞い（費用0.02%×2込み）
  doten         : 9:35〜10:00 の前足ドテン（次の足の始値約定、費用0.02%）
"""
import sys
import numpy as np
import pandas as pd
from datetime import time
from lab.intraday_data import fetch
from lab.premarket_select import daily_feats, pnl_late

C = 0.0002


def main(syms):
    rows = []
    for s in syms:
        d, D = daily_feats(s)
        for day, g in d.groupby(d.index.normalize()):
            if len(g) < 70 or pd.isna(D.at[day, "atr"]):
                continue
            f = D.loc[day]
            sg = 1 if f.gap > 0 else -1
            o, h, l, c = (g[x].to_numpy() for x in ("open", "high", "low", "close"))
            tm = np.array(g.index.time)
            i15 = np.searchsorted(tm, time(9, 45)) - 1
            i30 = np.searchsorted(tm, time(10, 0)) - 1
            mv = np.abs(np.diff(np.r_[o[0], c[:i30 + 1]])).sum()
            fb = 1 if c[0] >= o[0] else -1
            act = (tm >= time(9, 35)) & (tm < time(10, 0))
            rows.append({
                "sym": s, "day": day, "gz": f.gz,
                "ret15": sg * (c[i15] / o[0] - 1), "ret30": sg * (c[i30] / o[0] - 1),
                "er30": abs(c[i30] - o[0]) / mv if mv > 0 else 0,
                "first_with_gap": fb == sg,
                "drive": fb * (c[i30] / o[1] - 1) - 2 * C,
                "doten": pnl_late(o, h, l, c, act, True, True, C),
            })
    t = pd.DataFrame(rows)
    t["区分"] = pd.cut(t.gz, [0, 0.5, 1.0, 2.0, np.inf], right=False,
                     labels=["普段(<0.5)", "中(0.5-1)", "強い材料(1-2)", "決算級(≥2)"])
    t.to_csv("lab/news_open.csv", index=False)

    def agg(g):
        tt = lambda x: x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan
        return pd.Series({
            "日数": len(g),
            "15分後も窓方向%": (g.ret15 > 0).mean() * 100,
            "30分後も窓方向%": (g.ret30 > 0).mean() * 100,
            "窓方向30分bp": g.ret30.mean() * 1e4,
            "一方向度30分": g.er30.mean(),
            "初動5分に乗るbp": g.drive.mean() * 1e4, "t初動": tt(g.drive),
            "ドテンbp": g.doten.mean() * 1e4, "tドテン": tt(g.doten),
        })
    pd.set_option("display.width", 250)
    print(t.groupby("区分", observed=True).apply(agg).round(2).to_string())
    print()
    big = t[t.gz >= 1.0]
    print(big.groupby("sym").apply(agg)[["日数", "30分後も窓方向%", "窓方向30分bp", "初動5分に乗るbp", "t初動", "ドテンbp", "tドテン"]].round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or "SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split())
