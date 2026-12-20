"""intraday_jp_plan.md の D1〜D5。"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
df = pd.concat((pd.read_csv(f, usecols=["Date", "Code", "AdjO", "AdjC", "C", "H", "UL", "Va", "MktCap"], dtype={"Code": str}) for f in sorted((D / "all").glob("*.csv"))))
df["Date"] = pd.to_datetime(df.Date)
num = pd.to_numeric(df.Code.str[:4], errors="coerce")
df = df[~(num.between(1305, 1699) | num.between(2510, 2899))]
pv = lambda v: df.pivot(index="Date", columns="Code", values=v)
O, C, P, H, UL, VA, MC = (pv(v) for v in ("AdjO", "AdjC", "C", "H", "UL", "Va", "MktCap"))
stuck = ((UL == 1) & (P >= H))
gap = O / C.shift(1) - 1
idr = (C / O - 1).where(lambda v: v.abs() < 0.5)
elig = ((VA.rolling(20).mean() >= 5e8) & (P >= 100)).shift(1).fillna(False).astype(bool) & ~stuck.shift(1).fillna(False).astype(bool)
mkt = idr.where(elig).mean(axis=1)


def rep(name, s):
    s = s.dropna()
    a, b = s[s.index < "2025-09-01"], s[s.index >= "2025-09-01"]
    f = lambda x: f"{x.mean()*1e4:+.1f}bp(t{x.mean()/x.std()*np.sqrt(len(x)):+.2f})" if len(x) > 2 else "-"
    print(f"{name:34s} n{len(s):4d} 平均 {f(s)}  前半 {f(a)}  後半 {f(b)}  勝率 {(s>0).mean()*100:.0f}%")


t = pd.read_csv(D / "13060.csv", parse_dates=["Date"]).set_index("Date")
ti = -(t.AdjC / t.AdjO - 1)
tg = t.AdjO / t.AdjC.shift(1) - 1
rep("D1 1306 日中ショート 全日", ti)
rep("D1 1306 日中ショート 前夜≥+1%", ti[tg >= 0.01])
rep("D1 1306 日中ショート 前夜≤−1%", ti[tg <= -0.01])
g = gap.where(elig)
rk = g.rank(axis=1, ascending=False)
rb = g.rank(axis=1, ascending=True)
rep("D2 ギャップ上位20 売り（絶対）", -idr.where(rk <= 20).mean(axis=1))
rep("D2 ギャップ上位20 売り（市場比）", -(idr.where(rk <= 20).mean(axis=1) - mkt))
rep("D2 ギャップ下位20 買い（絶対）", idr.where(rb <= 20).mean(axis=1))
rep("D2 ギャップ下位20 買い（市場比）", idr.where(rb <= 20).mean(axis=1) - mkt)
el3 = ((VA.rolling(20).mean() >= 1e8) & (P >= 100)).shift(1).fillna(False).astype(bool)
rep("D3 前日S高張り付き 翌日日中 買い", idr.where(stuck.shift(1).fillna(False).astype(bool) & el3).mean(axis=1))
q = MC.shift(1).where(el3).rank(axis=1, pct=True)
rep("D4 小型下位20% 日中ショート（絶対）", -idr.where(el3 & (q <= 0.2)).mean(axis=1))
rep("D4 小型下位20% 日中ショート（市場比）", -(idr.where(el3 & (q <= 0.2)).mean(axis=1) - mkt))
pr = idr.shift(1).where(elig).rank(axis=1, ascending=False)
rep("D5 前日日中上位20 翌日日中 売り", -idr.where(elig & (pr <= 20)).mean(axis=1))
rep("参考 市場平均 日中", mkt)
