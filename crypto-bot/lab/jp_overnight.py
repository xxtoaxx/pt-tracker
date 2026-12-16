"""日本ETFのオーバーナイト効果（引成買い→翌寄成売り）。J-Quants 2024-09〜2026-09。
配当落ち日の夜間は分配金分だけ下がるので、7/1-7/15と1/1-1/15の夜間を除いた版も表示（1306/1321/1348は7月、2558/1633は1/7月）。
"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
names = {"13060": "TOPIX 1306", "13210": "日経225 1321", "13480": "TOPIX 1348", "15700": "日経レバ 1570", "25580": "S&P500 2558", "16330": "不動産 1633"}
rows = []
for c, nm in names.items():
    x = pd.read_csv(D / f"{c}.csv", parse_dates=["Date"]).set_index("Date")
    o, cl = x.AdjO, x.AdjC
    on = (o / cl.shift(1) - 1).dropna()
    idr = (cl / o - 1).dropna()
    ex = ((on.index.month.isin([1, 7])) & (on.index.day <= 15))
    on2 = on[~ex]
    t = lambda s: s.mean() / s.std() * np.sqrt(len(s))
    rows.append({"ETF": nm, "日数": len(on), "夜間bp": round(on.mean() * 1e4, 1), "t": round(t(on), 2),
                 "夜間bp(配当期除く)": round(on2.mean() * 1e4, 1), "t2": round(t(on2), 2),
                 "日中bp": round(idr.mean() * 1e4, 1), "t日中": round(t(idr), 2),
                 "夜間累計%": round(((1 + on).prod() - 1) * 100, 1), "日中累計%": round(((1 + idr).prod() - 1) * 100, 1),
                 "B&H%": round((cl.iloc[-1] / cl.iloc[0] - 1) * 100, 1),
                 "夜間 往復0bp SR": round(on.mean() / on.std() * np.sqrt(245), 2),
                 "日中 SR": round(idr.mean() / idr.std() * np.sqrt(245), 2)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
