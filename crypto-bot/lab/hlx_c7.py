import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import prep, run
from hlx import P
import numpy as np, pandas as pd
b=P["c"]["BTC"]; reg=(b>b.rolling(50).mean())
A,B=[],[]
for n in P["c"].columns:
    if n in ("BTC","ETH"): continue
    k=pd.DataFrame({"open":P["o"][n],"high":P["h"][n],"low":P["l"][n],"close":P["c"][n]}).dropna(); k=k[k.index>="2023-06-01"]
    if len(k)<=220: continue
    k=prep(k,20); f=reg.reindex(k.index).fillna(False).values
    A.append(run(k,1,0.001,10,filt=f)); B.append(run(k,1,0.001,10,filt=~f))
for nm,X in [("BTC強気時",A),("BTC弱気時",B)]:
    T=pd.concat(X); T["t"]=pd.to_datetime(T.t)
    for p,m in [("dev",T.t<"2025-07-01"),("hold",T.t>="2025-07-01")]:
        r=T[m].r; print(f"C7 {nm} {p}: n={len(r)} mean={r.mean()*100:+.3f}% t={r.mean()/r.std()*np.sqrt(len(r)):+.2f} win={(r>0).mean():.0%}")
