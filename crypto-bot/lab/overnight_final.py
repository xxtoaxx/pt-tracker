"""オーバーナイト 2026最終検証（1回のみ）。主: QQQ 往復1bp。参考: SPY/IWM/XLK。"""
import numpy as np, pandas as pd
from lab.research3 import D
for s in ["QQQ", "SPY", "IWM", "XLK"]:
    x = pd.read_csv(D / "stocks" / f"{s}.csv", parse_dates=["date"]).set_index("date")
    on = (x.open / x.close.shift(1) - 1).loc["2026"]
    dy = (x.close / x.open - 1).loc["2026"]
    bh = x.close.loc["2026"].iloc[-1] / x.close.loc[:"2025"].iloc[-1] - 1
    q = on - 1e-4
    print(f"{s}: 日数{len(on)} 夜間平均 {on.mean()*1e4:.2f}bp t {on.mean()/on.std()*np.sqrt(len(on)):.2f} | 往復1bp 累計 {((1+q).prod()-1)*100:.1f}% SR {q.mean()/q.std()*np.sqrt(252):.2f} | 日中累計 {((1+dy).prod()-1)*100:.1f}% | B&H {bh*100:.1f}%")
