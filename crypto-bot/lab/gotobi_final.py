"""五十日 9:55売り→15:00買戻し の2026最終検証（1回のみ）。開発: 2005-2025 平均+3.64銭 t4.09、他の日との差 t3.03、18/21年プラス。"""
import numpy as np, pandas as pd, lab.gotobi as g
rows = []
for d in g.days:
    if g.bizday(d) and d.year == 2026:
        rows.append(dict(d=pd.Timestamp(d), g=d in g.G, a=g.px(d, "09:55"), b=g.px(d, "15:00")))
r = pd.DataFrame(rows).dropna().set_index("d")
r["s"] = r.a - r.b - 0.003
for nm, mk in (("五十日", r.g), ("他の日", ~r.g)):
    s = r.s[mk]
    print(f"2026 {nm}: n {len(s)} 平均 {s.mean()*100:.2f}銭 t {s.mean()/s.std()*np.sqrt(len(s)):.2f} 勝率 {(s>0).mean()*100:.0f}% 合計 {s.sum()*100:.1f}銭")
print("期間", r.index[0].date(), r.index[-1].date())
