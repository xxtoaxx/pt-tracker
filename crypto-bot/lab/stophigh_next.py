"""D3 深掘り: 前日ストップ高張り付き引け → 翌日 寄りで空売り・引けで買戻し。
貸借銘柄（制度信用で売れる）に限定した版、ギャップ別、売買代金別、銘柄集中、トレード単位の分布。"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
df = pd.concat((pd.read_csv(f, usecols=["Date", "Code", "O", "AdjO", "AdjC", "C", "H", "L", "UL", "LL", "Va"], dtype={"Code": str}) for f in sorted((D / "all").glob("*.csv"))))
df["Date"] = pd.to_datetime(df.Date)
num = pd.to_numeric(df.Code.str[:4], errors="coerce")
df = df[~(num.between(1305, 1699) | num.between(2510, 2899))]
pv = lambda v: df.pivot(index="Date", columns="Code", values=v)
O, C, P, H, L, UL, LL, VA, AO, AC = (pv(v) for v in ("O", "AdjC", "C", "H", "L", "UL", "LL", "Va", "AdjO", "AdjC"))
stuck = (UL == 1) & (P >= H)
m = pd.read_csv(D / "master.csv", dtype={"Code": str})
taishaku = set(m[m.MrgnNm.astype(str).str.contains("貸借")].Code)
rows = []
prev = stuck.shift(1).fillna(False).astype(bool)
va20 = VA.rolling(20).mean().shift(1)
for d in prev.index[1:]:
    for c in prev.columns[prev.loc[d].values]:
        o, cl = AO.at[d, c], AC.at[d, c]
        if np.isnan(o) or np.isnan(cl):
            continue
        g = o / AC.shift(1).at[d, c] - 1
        rows.append(dict(date=d, code=c, gap=g, short=-(cl / o - 1), va=va20.at[d, c], uopen=UL.at[d, c] == 1 and AO.at[d, c] >= H.at[d, c] * 0 + AO.at[d, c],
                         stuck2=bool(stuck.at[d, c]), tai=c in taishaku, rawP=P.shift(1).at[d, c]))
t = pd.DataFrame(rows)
t = t[t.short.abs() < 0.5]
def rep(nm, x):
    s = x.short
    dd = x.groupby("date").short.mean()
    print(f"{nm:30s} 件数{len(s):5d} 日数{len(dd):4d} 1件平均 {s.mean()*100:+.2f}% 中央 {s.median()*100:+.2f}% 勝率 {(s>0).mean()*100:.0f}% 日次t {dd.mean()/dd.std()*np.sqrt(len(dd)):+.2f} | 前半 {x[x.date<'2025-09-01'].short.mean()*100:+.2f}% 後半 {x[x.date>='2025-09-01'].short.mean()*100:+.2f}%")
rep("全部（売買代金≥0）", t)
rep("売買代金≥1億", t[t.va >= 1e8])
rep("売買代金≥5億", t[t.va >= 5e8])
rep("貸借銘柄のみ", t[t.tai])
rep("貸借 & 代金≥1億", t[t.tai & (t.va >= 1e8)])
for lo, hi in ((-1, 0), (0, .05), (.05, .10), (.10, 1)):
    rep(f"寄りギャップ {lo*100:+.0f}〜{hi*100:+.0f}%", t[(t.gap > lo) & (t.gap <= hi)])
rep("翌日もS高張り付きで引けた分", t[t.stuck2])
x = t[t.tai & (t.va >= 1e8)]
print("年別(貸借&1億):", x.groupby(x.date.dt.year).short.agg(["size", "mean"]).assign(mean=lambda v: (v["mean"] * 100).round(2)).to_dict("index"))
print("1件の分布 % (貸借&1億):", (x.short.quantile([.05, .25, .5, .75, .95]) * 100).round(1).to_dict(), "最悪", round(x.short.min() * 100, 1))
print("銘柄数", x.code.nunique(), "上位銘柄の寄与:", (x.groupby("code").short.sum() * 100).sort_values().tail(3).round(0).to_dict())
t.to_csv(D / "stophigh_next.csv", index=False)
