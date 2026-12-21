import numpy as np, pandas as pd
from pathlib import Path
H=Path(__file__).resolve().parents[1]/"data/hl/candles"
S="AAPL AMD AVGO GOOGL INTC META MU NBIS NVDA ORCL PLTR SNDK SOXL SP500 XYZ100".split()
F=[f"xyz_{s}" for s in S]+["mkts_US500","mkts_USTECH"]
rows=[]
for f in F:
    k=pd.read_csv(H/f"{f}_1h.csv",parse_dates=["t"]); k.index=k.t.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    o=k.o
    for d in sorted(set(o.index.date)):
        d=pd.Timestamp(d).tz_localize("America/New_York")
        t9=d+pd.Timedelta("9h"); t16=d+pd.Timedelta("16h")
        if t9 not in o.index or t16 not in o.index or d.dayofweek>4: continue
        # 前の取引日16:00
        prev=d-pd.Timedelta("3D") if d.dayofweek==0 else d-pd.Timedelta("1D")
        tp=prev+pd.Timedelta("16h")
        if tp not in o.index: continue
        g=o[t9]/o[tp]-1; r=o[t16]/o[t9]-1
        rows.append(dict(sym=f,date=d.date(),mon=d.dayofweek==0,gap=g,r=r))
D=pd.DataFrame(rows); D["fade"]=-np.sign(D.gap)*D.r-0.0007
for nm,m in [("X1 週末逆張り(月曜)",D.mon),("X2 平日夜間逆張り(火-金)",~D.mon)]:
    x=D[m]; g=x.groupby("date").fade.mean()
    print(f"{nm}: n={len(x)} 日数={len(g)} 平均{x.fade.mean()*100:+.3f}% 日次クラスタt={g.mean()/g.std()*np.sqrt(len(g)):+.2f} 勝率{(x.fade>0).mean():.0%} | 相関(gap,r)={x.gap.corr(x.r):+.3f}")
    big=x[x.gap.abs()>x.gap.abs().quantile(.8)]; gb=big.groupby("date").fade.mean()
    print(f"   参考: |gap|上位20%のみ n={len(big)} 平均{big.fade.mean()*100:+.3f}% t={gb.mean()/gb.std()*np.sqrt(len(gb)):+.2f}")
print("期間", D.date.min(), D.date.max())
