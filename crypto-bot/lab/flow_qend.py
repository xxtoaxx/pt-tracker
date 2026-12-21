import pandas as pd, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data"
def ffload(f,skip):
    x=pd.read_csv(D/"ff"/f,skiprows=skip,index_col=0); x.index=pd.to_datetime(x.index.astype(str).str.strip(),format="%Y%m%d",errors="coerce")
    return x[x.index.notna()].apply(pd.to_numeric,errors="coerce")/100
us=ffload("F-F_Research_Data_Factors_daily.csv",3)["Mkt-RF"].dropna()
jp=ffload("Japan_3_Factors_Daily.csv",6)
fx=pd.read_csv(D/"histdata/usdjpy_1d.csv",index_col=0,parse_dates=True).close.reindex(jp.index,method="ffill")
jpr=((1+jp["Mkt-RF"]+jp["RF"])*(fx/fx.shift(1))-1-jp["RF"]).dropna()   # 近似: 円建て超過
def qtest(r,name,split):
    q=r.index.to_period("Q"); rows=[]
    for p,g in r.groupby(q):
        if len(g)<40: continue
        sig=(1+g.iloc[:-8]).prod()-1; last=(1+g.iloc[-5:]).prod()-1
        rows.append((p.end_time,sig,-np.sign(sig)*last))
    x=pd.DataFrame(rows,columns=["t","sig","p"]).set_index("t")
    for nm,m in [("dev",x.index<split),("hold",x.index>=split)]:
        y=x[m]; print(f"{name} {nm}: n={len(y)} 平均{y.p.mean()*100:+.3f}% t={y.p.mean()/y.p.std()*np.sqrt(len(y)):+.2f} 勝率{(y.p>0).mean():.0%}")
qtest(us[us.index>="1950-01-01"],"F2 米国","2013-01-01")
qtest(jpr,"F2 日本(参考)","2016-01-01")
