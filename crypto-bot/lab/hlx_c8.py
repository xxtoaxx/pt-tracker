import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from hlx import P, top, R, rep
import numpy as np, pandas as pd
C=P["c"]; first=C.apply(lambda s: s.first_valid_index())
rows=[]
for n,t0 in first.items():
    if t0 < pd.Timestamp("2023-06-01") or n in ("BTC","ETH"): continue
    s=C[n].dropna()
    if len(s)<31: continue
    rows.append((n,t0,-(s.iloc[30]/s.iloc[1]-1)-0.001))
T=pd.DataFrame(rows,columns=["coin","t","r"])
for p,m in [("dev",T.t<"2025-07-01"),("hold",T.t>="2025-07-01")]:
    r=T[m].r; print(f"C8 new-listing short {p}: n={len(r)} mean={r.mean()*100:+.2f}% median={r.median()*100:+.2f}% t={r.mean()/r.std()*np.sqrt(len(r)):+.2f} win={(r>0).mean():.0%} worst={r.min()*100:+.0f}%")
T.to_csv("data/hl/c8_trades.csv",index=False)
# C9
alt=top.copy(); alt[["BTC","ETH"]]=False
w=alt.div(alt.sum(axis=1),axis=0).fillna(0)
wl=w.shift(1); pr=R["BTC"].fillna(0)-(wl*R.fillna(0)).sum(axis=1)
pr=pr[(alt.sum(axis=1).shift(1)>=10)&(pr.index>="2023-06-01")]
rep(pr-0.0005*0.1,"C9 BTC long / alt short")
