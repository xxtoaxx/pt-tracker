"""jp_overnight_xs_plan.md の X1〜X5。"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq" / "all"
fs = sorted(D.glob("*.csv"))
df = pd.concat((pd.read_csv(f, usecols=["Date", "Code", "AdjO", "AdjC", "C", "H", "UL", "Va", "MktCap"], dtype={"Code": str}) for f in fs))
df["Date"] = pd.to_datetime(df.Date)
c4 = df.Code.str[:4]
num = pd.to_numeric(c4, errors="coerce")
df = df[~(num.between(1305, 1699) | num.between(2510, 2899))]
O = df.pivot(index="Date", columns="Code", values="AdjO")
C = df.pivot(index="Date", columns="Code", values="AdjC")
P = df.pivot(index="Date", columns="Code", values="C")
VA = df.pivot(index="Date", columns="Code", values="Va")
MC = df.pivot(index="Date", columns="Code", values="MktCap")
H = df.pivot(index="Date", columns="Code", values="H")
UL = df.pivot(index="Date", columns="Code", values="UL")
stuck = ((UL == 1) & (P >= H)).shift(1).fillna(False).astype(bool)  # 前日ストップ高張り付き引け=引成で買えない
on = O / C.shift(1) - 1            # 日付tの夜間 = t-1引け→t寄り
idr = C / O - 1
elig = ((VA.rolling(20).mean() >= 1e8) & (P >= 100)).shift(1)   # 前日時点で判定
on = on.where(elig & (on.abs() < 0.5) & ~stuck)
idx = on.index
exm = idx.month.isin([3, 6, 9, 12]) & (idx.day >= 26)
on = on[~exm]
print("日数", len(on), "平均銘柄数", int(on.notna().sum(axis=1).mean()), "期間", f"{on.index[0]:%Y-%m-%d}〜{on.index[-1]:%Y-%m-%d}")
mkt = on.mean(axis=1)
half = on.index < "2025-09-01"


def rep(name, s):
    s = s.dropna()
    out = [name, f"{s.mean()*1e4:.1f}bp", f"t {s.mean()/s.std()*np.sqrt(len(s)):.2f}"]
    for lab_, m in (("前半", s.index < "2025-09-01"), ("後半", s.index >= "2025-09-01")):
        x = s[m]
        out.append(f"{lab_} {x.mean()*1e4:.1f}bp(t {x.mean()/x.std()*np.sqrt(len(x)):.2f})")
    print("  ".join(out))


rep("市場平均 夜間", mkt)
rep("市場平均 日中", idr.where(elig).mean(axis=1).reindex(on.index))
# X1
q = MC.shift(1).reindex(on.index).where(on.notna()).rank(axis=1, pct=True)
for k in range(5):
    m = (q > k / 5) & (q <= (k + 1) / 5)
    rep(f"X1 規模Q{k+1} 夜間", on.where(m).mean(axis=1))
    rep(f"X1 規模Q{k+1} 日中", idr.reindex(on.index).where(m.shift(-1).fillna(False).astype(bool) if False else m).mean(axis=1))
# X2
onf = (O / C.shift(1) - 1).where(lambda v: v.abs() < 0.5)
past = np.log1p(onf).rolling(20).sum().shift(1).reindex(on.index).where(on.notna())
r2 = past.rank(axis=1, pct=True)
rep("X2 夜間モメ上位 超過", on.where(r2 > 0.8).mean(axis=1) - mkt)
rep("X2 夜間モメ下位 超過", on.where(r2 <= 0.2).mean(axis=1) - mkt)
# X3
r3 = idr.shift(1).reindex(on.index).where(on.notna()).rank(axis=1, pct=True)
rep("X3 前日日中下位 超過", on.where(r3 <= 0.2).mean(axis=1) - mkt)
rep("X3 前日日中上位 超過", on.where(r3 > 0.8).mean(axis=1) - mkt)
# X4
mi = idr.where(elig).mean(axis=1).shift(1).reindex(on.index)
rep("X4 前日 市場日中≤-0.5% → 夜間", mkt[mi <= -0.005])
rep("X4 それ以外 → 夜間", mkt[mi > -0.005])
# X5
for d, nm in enumerate("月火水木金"):
    rep(f"X5 {nm}曜朝", mkt[mkt.index.dayofweek == d])
