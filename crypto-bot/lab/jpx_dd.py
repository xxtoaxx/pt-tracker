import pandas as pd, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data"
ff=pd.read_csv(D/"ff/Japan_3_Factors_Daily.csv",skiprows=6,index_col=0)
ff.index=pd.to_datetime(ff.index.astype(str).str.strip(),format="%Y%m%d",errors="coerce"); ff=ff[ff.index.notna()].astype(float)/100
fx=pd.read_csv(D/"histdata/usdjpy_1d.csv",index_col=0,parse_dates=True).close
fx=fx.reindex(ff.index,method="ffill")
mkt=(1+ff["Mkt-RF"]+ff["RF"])*(fx/fx.shift(1))-1        # 円建て市場リターン(近似)
mkt=mkt.dropna(); mkt=mkt[mkt.index>="2015-06-01"]
W=pd.read_csv(D/"jpx/inv_weekly.csv",parse_dates=["week_end"]).set_index("week_end")
for k in ["indiv","foreign","trust","itrust","bizco"]:
    W[k]=(W[k+"_b"]-W[k+"_s"])/(W[k+"_b"]+W[k+"_s"])   # 差引/売買合計
def fwd(t0, days):
    m=mkt[mkt.index>t0].iloc[:days]; return (1+m).prod()-1 if len(m)==days else np.nan
# 公表= 週末+6日(木), 適用= 公表翌営業日から
W["r1"]=[fwd(e+pd.Timedelta("6D"),5) for e in W.index]
W["r4"]=[fwd(e+pd.Timedelta("6D"),20) for e in W.index]
W["r_same"]=[fwd(e-pd.Timedelta("5D"),5) for e in W.index]  # 参考: 同じ週(後知恵, 取引不可)
def test(sig, ret, name, sign=1):
    x=pd.DataFrame({"s":sig,"r":ret}).dropna(); x["p"]=sign*np.sign(x.s)*x.r
    out=[]
    for nm,m in [("dev",x.index<"2022-01-01"),("hold",x.index>="2022-01-01")]:
        y=x[m]; out.append(f"{nm} n={len(y)} 平均{y.p.mean()*100:+.3f}% t={y.p.mean()/y.p.std()*np.sqrt(len(y)):+.2f} 相関{y.s.corr(y.r):+.3f}")
    print(f"{name:34s}", " | ".join(out))
test(W.foreign,W.r1,"D1 海外 順張り 翌週",+1)
test(W.indiv,W.r1,"D2 個人 逆張り 翌週",-1)
c13=W[["foreign","indiv"]].rolling(13).sum()
test(c13.foreign,W.r4,"D3a 海外13週累計 順張り 4週",+1)
test(c13.indiv,W.r4,"D3b 個人13週累計 逆張り 4週",-1)
print("\n参考(取引不可・同時点): 同週リターンとの相関 海外",round(W.foreign.corr(W.r_same),3),"個人",round(W.indiv.corr(W.r_same),3),"信託",round(W.trust.corr(W.r_same),3))
