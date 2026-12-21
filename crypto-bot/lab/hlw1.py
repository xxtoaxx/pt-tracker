import json, glob, numpy as np, pandas as pd
from pathlib import Path
def spearmanr(a,b):
    r=pd.Series(a).rank().corr(pd.Series(b).rank()); n=len(a); t=r*np.sqrt((n-2)/(1-r*r))
    from math import erfc, sqrt
    return r, erfc(abs(t)/sqrt(2))
H=Path(__file__).resolve().parents[1]/"data/hl"
a0,a1,b1=[pd.Timestamp(x).value//10**6 for x in ("2025-07-01","2026-07-01","2026-12-20")]
def at(h,t):
    h=[(int(x),float(y)) for x,y in h]; v=[y for x,y in h if x<=t]; return v[-1] if v else 0.0
rows=[]
for f in glob.glob(str(H/"pfw/*.json")):
    x=dict(json.load(open(f)))["perpAllTime"]; p=x["pnlHistory"]; av=x["accountValueHistory"]
    if not p: continue
    pa=at(p,a1)-at(p,a0); pb=at(p,b1)-at(p,a1)
    ava=max([float(y) for t,y in av if a0<=int(t)<=a1] or [0]); avb=max([float(y) for t,y in av if a1<=int(t)<=b1] or [0])
    rows.append(dict(addr=Path(f).stem,pa=pa,pb=pb,ava=ava,avb=avb))
d=pd.DataFrame(rows); d=d[(d.ava>1e3)&(d.avb>1e3)]   # 両期間で稼働していた口座
d["ra"]=d.pa/d.ava; d["rb"]=d.pb/d.avb
print("口座数",len(d), "A期勝ち率",f"{(d.pa>0).mean():.0%}","B期勝ち率",f"{(d.pb>0).mean():.0%}")
for k,kb in [("pa","pb"),("ra","rb")]:
    r,p=spearmanr(d[k],d[kb]); d["dec"]=pd.qcut(d[k].rank(method="first"),10,labels=False)
    g=d.groupby("dec").agg(n=(kb,"size"),B_median=(kb,"median"),B_win=(kb,lambda s:(s>0).mean()))
    print(f"\n[{k}で順位付け] 順位相関 rho={r:+.3f} p={p:.4f}"); print(g.round(3).to_string())
d.to_csv(H/"w1.csv",index=False)
