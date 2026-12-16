"""オーバーナイト効果の頑健性（P4 深掘り、追加試行）。引け買い→翌寄り売り。コストは往復bp。"""
import numpy as np, pandas as pd
from lab.research4 import ld, rf_d
syms = ["SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "EWJ", "GLD", "TLT", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLU", "XLI", "XLB"]
rows, yr = [], {}
for s in syms:
    x = ld(s).loc["1997":]
    on = (x.open / x.close.shift(1) - 1).dropna()
    bh = x.close.pct_change().dropna()
    yr[s] = on.groupby(on.index.year).mean() * 1e4
    r = {"銘柄": s, "夜間 平均bp": round(on.mean() * 1e4, 2), "t": round(on.mean() / on.std() * np.sqrt(len(on)), 2),
         "2009〜bp": round(on.loc["2009":].mean() * 1e4, 2), "t09": round(on.loc["2009":].mean() / on.loc["2009":].std() * np.sqrt(len(on.loc["2009":])), 2),
         "日中 平均bp": round((x.close / x.open - 1).mean() * 1e4, 2), "B&H SR": round(bh.mean() / bh.std() * np.sqrt(252), 2)}
    for c in (1, 2):
        q = on - c / 1e4
        r[f"夜間SR 往復{c}bp"] = round(q.mean() / q.std() * np.sqrt(252), 2)
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
Y = pd.DataFrame(yr)
print("\n年別 夜間平均bp（SPY/QQQ/IWM）\n", Y[["SPY", "QQQ", "IWM"]].round(1).T.to_string())
print("SPY 夜間が2bp超の年", (Y.SPY > 2).sum(), "/", Y.SPY.notna().sum())
