"""開発期間の事前登録ルールの頑健性点検(ルール変更なし・新規の合否判定なし)"""
import numpy as np, pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data/jq"
df=pd.concat(pd.read_csv(f,usecols=["Date","Code","C","H","L","UL","Va","AdjO","AdjH","AdjC"],dtype={"Code":str}) for f in sorted((D/"all").glob("*.csv")))
df["Date"]=pd.to_datetime(df.Date); df=df[df.Date<="2026-09-18"]
n=pd.to_numeric(df.Code.str[:4],errors="coerce"); df=df[~(n.between(1305,1699)|n.between(2510,2899))]
pv=lambda v:df.pivot(index="Date",columns="Code",values=v)
P,H,UL,VA,AO,AH,AC=(pv(v) for v in ("C","H","UL","Va","AdjO","AdjH","AdjC"))
stuck0=(UL==1)&(P>=H); stuck=stuck0.shift(1).fillna(False).astype(bool)
va20=VA.rolling(20).mean().shift(1)
m=pd.read_csv(D/"master.csv",dtype={"Code":str}); tai=set(m[m.MrgnNm.astype(str).str.contains("貸借")].Code)
etf=pd.read_csv(D/"13060.csv"); etf["Date"]=pd.to_datetime(etf.Date); etf=etf.set_index("Date")
mk=(etf.AdjC/etf.AdjO-1)
rows=[]
for d in stuck.index[1:]:
    for c in stuck.columns[stuck.loc[d].values]:
        o,cl,pc=AO.at[d,c],AC.at[d,c],AC.shift(1).at[d,c]
        if np.isnan(o) or np.isnan(cl): continue
        g=o/pc-1
        if c in tai and va20.at[d,c]>=1e8 and g>=0.10:
            rows.append(dict(date=d,code=c,gap=g,short=-(cl/o-1),mae=AH.at[d,c]/o-1,ul2=bool(UL.at[d,c]==1),mkt=mk.get(d,np.nan)))
t=pd.DataFrame(rows); t=t[t.short.abs()<0.5]
dd=lambda x:x.groupby("date").short.mean()
T=lambda s:s.mean()/s.std()*np.sqrt(len(s))
print(f"再現: 件数{len(t)} 1件平均{t.short.mean()*100:+.2f}% 日次t={T(dd(t)):+.2f} 勝率{(t.short>0).mean():.0%}")
for c in (0.001,0.003,0.005):
    x=t.assign(short=t.short-c); print(f" コスト/滑り {c*100:.1f}%: 平均{x.short.mean()*100:+.2f}% 日次t={T(dd(x)):+.2f}")
s=t.sort_values("short")
print(f" 上位10件(最大勝ち)除外: 平均{s.iloc[:-10].short.mean()*100:+.2f}% t={T(dd(s.iloc[:-10])):+.2f}")
print(f" 最悪5件: {(s.short.head(5)*100).round(1).tolist()}  当日再びS高(UL=1): {t.ul2.mean():.0%} その時の平均{t[t.ul2].short.mean()*100:+.1f}%")
print(f" 日中の最大含み損(高値/寄り) 中央{t.mae.median()*100:.1f}% 90%点{t.mae.quantile(.9)*100:.1f}% 最大{t.mae.max()*100:.1f}%")
x=t.dropna(subset=["mkt"]); b=np.polyfit(-x.mkt,x.short,1)[0]
print(f" 市場(1306寄→引)とのβ(ショート側) {b:+.2f}  市場要因除去後 平均{(x.short+x.mkt*b*-1*-1 - b*(-x.mkt)).mean()*100:+.2f}%")
print(" 月別:", (t.groupby(t.date.dt.to_period('M')).short.mean()*100).round(1).to_dict())
pdays=t.groupby("date").size(); print(f" 1日あたり件数 平均{pdays.mean():.1f} 最大{pdays.max()} / 取引日のある割合 {len(pdays)/stuck.shape[0]:.0%}")
print(" ギャップ別:", t.groupby(pd.cut(t.gap,[.1,.15,.2,.3,1])).short.agg(['size','mean']).round(4).to_dict('index'))
