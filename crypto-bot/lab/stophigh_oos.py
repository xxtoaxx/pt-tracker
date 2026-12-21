"""事前登録ルール(stophigh_oos_plan.md)を開発期間外(2026-09-19以降)のデータにのみ適用。ルール変更不可。"""
import numpy as np, pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data/jq"; DEV_END=pd.Timestamp("2026-09-18")
fs=sorted((D/"all").glob("*.csv"))[-40:]          # 売買代金20日平均に必要な分だけ
df=pd.concat(pd.read_csv(f,usecols=["Date","Code","C","H","UL","Va","AdjO","AdjC"],dtype={"Code":str}) for f in fs)
df["Date"]=pd.to_datetime(df.Date)
n=pd.to_numeric(df.Code.str[:4],errors="coerce"); df=df[~(n.between(1305,1699)|n.between(2510,2899))]
pv=lambda v:df.pivot(index="Date",columns="Code",values=v)
P,H,UL,VA,AO,AC=(pv(v) for v in ("C","H","UL","Va","AdjO","AdjC"))
stuck=((UL==1)&(P>=H)).shift(1).fillna(False).astype(bool)
va20=VA.rolling(20).mean().shift(1)
m=pd.read_csv(D/"master.csv",dtype={"Code":str}); tai=set(m[m.MrgnNm.astype(str).str.contains("貸借")].Code)
rows=[]
for d in stuck.index:
    if d<=DEV_END: continue
    for c in stuck.columns[stuck.loc[d].values]:
        o,cl,pc=AO.at[d,c],AC.at[d,c],AC.shift(1).at[d,c]
        if np.isnan(o) or np.isnan(cl): continue
        g=o/pc-1
        if c in tai and va20.at[d,c]>=1e8 and g>=0.10:
            rows.append(dict(date=d.date(),code=c,gap=round(g*100,1),short=round(-(cl/o-1)*100,2)))
t=pd.DataFrame(rows); t.to_csv(D/"stophigh_oos_trades.csv",index=False)
print(t.to_string() if len(t) else "該当なし")
if len(t):
    dd=t.groupby("date").short.mean()
    print(f"OOS 件数{len(t)} 日数{len(dd)} 1件平均{t.short.mean():+.2f}% 勝率{(t.short>0).mean():.0%} 日次t={dd.mean()/dd.std()*np.sqrt(len(dd)) if len(dd)>1 else float('nan'):+.2f}")
print("OOSデータ期間:", stuck.index[stuck.index>DEV_END].min(), "〜", stuck.index.max())
