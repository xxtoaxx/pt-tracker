import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import prep, run, summ
from hlx import P, liq
import numpy as np, pandas as pd
def ks():
    for n in P["c"].columns:
        k=pd.DataFrame({"open":P["o"][n],"high":P["h"][n],"low":P["l"][n],"close":P["c"][n]}).dropna()
        k=k[k.index>="2023-06-01"]          # HL上場後の実取引期間に限定(バックフィル除外)
        lq=liq[n].reindex(k.index)
        if len(k)>220: yield prep(k,20), (lq.rank(pct=True)>0).values, lq
A=[];Rn=[]; rng=np.random.default_rng(3)
for k,_,lq in ks():
    t=run(k,1,0.001,10); A.append(t)
    rate=max(len(t),1)/len(k)*3
    for _ in range(10):
        k2=k.copy(); k2["dh"]=-np.inf
        Rn.append(run(k2,1,0.001,10,filt=rng.random(len(k2))<rate))
T=pd.concat(A); T["t"]=pd.to_datetime(T.t); RN=pd.concat(Rn); RN["t"]=pd.to_datetime(RN.t)
for nm,m1,m2 in [("dev",T.t<"2025-07-01",RN.t<"2025-07-01"),("hold",T.t>="2025-07-01",RN.t>="2025-07-01")]:
    a=T[m1].r; b=RN[m2].r
    print(f"C5 {nm}: breakout n={len(a)} {a.mean()*100:+.3f}% | random {b.mean()*100:+.3f}% | 上乗せ {(a.mean()-b.mean())*100:+.3f}% t≈{(a.mean()-b.mean())/(a.std()/np.sqrt(len(a))):+.2f}")
