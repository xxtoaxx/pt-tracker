import numpy as np, pandas as pd, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
COST = 0.001
def load(s):
    k = pd.read_csv(D/f"{s}_jpy_4hour.csv", parse_dates=["time"]).set_index("time")
    k = k[k.volume > 0]
    tr = pd.concat([k.high-k.low,(k.high-k.close.shift()).abs(),(k.low-k.close.shift()).abs()],axis=1).max(axis=1)
    k["atr"] = tr.rolling(14).mean()
    k["r120"] = k.close/k.close.shift(120)-1
    hi, lo = k.high.rolling(18).max(), k.low.rolling(18).min()
    k["pos3d"] = (k.close-lo)/(hi-lo)
    k["dh"] = k.high.rolling(120).max().shift(); k["dl"] = k.low.rolling(120).min().shift()
    return k.dropna()
def signal(k, rule, rng=None):
    if rule == "R1":
        u = rng.random(len(k)); s = np.where(u < 0.02, np.where(rng.random(len(k))<.5,1,-1), 0)
    elif rule == "R2":
        d = np.sign(k.r120.values); p = k.pos3d.values
        s = np.where((d>0)&(p<=0.5),1,np.where((d<0)&(p>=0.5),-1,0))
    elif rule == "R3":
        s = np.where(k.close.values>k.dh.values,1,np.where(k.close.values<k.dl.values,-1,0))
    return s
def run(k, s):
    c,h,l,a = k.close.values,k.high.values,k.low.values,k.atr.values; T=[]; i=0; n=len(k)
    while i < n-1:
        if s[i]==0: i+=1; continue
        d=s[i]; p0=c[i]; stop=p0-d*a[i]; best=p0; j=i+1
        while j<n:
            if d>0:
                if l[j]<=stop: px=stop; break
                best=max(best,h[j]); stop=max(stop,best-2*a[i])
            else:
                if h[j]>=stop: px=stop; break
                best=min(best,l[j]); stop=min(stop,best+2*a[i])
            if j-i>=42: px=c[j]; break
            j+=1
        else: px=c[-1]; j=n-1
        T.append((k.index[i], d*(px/p0-1)-COST, j-i)); i=j+1
    return pd.DataFrame(T, columns=["t","r","bars"])
def st(t):
    if len(t)<2: return "n<2"
    return f"n={len(t):4d} mean={t.r.mean()*100:+.3f}% t={t.r.mean()/t.r.std()*np.sqrt(len(t)):+.2f} win={(t.r>0).mean():.0%} hold={t.bars.median()*4:.0f}h"
if __name__=="__main__":
    per = sys.argv[1] if len(sys.argv)>1 else "dev"
    for rule in ["R1","R2","R3"]:
        allt=[]
        for s in ["btc","eth","xrp"]:
            k=load(s)
            k = k[k.index < "2024-01-01"] if per=="dev" else k[k.index >= "2024-01-01"]
            if rule=="R1":
                rng=np.random.default_rng(0); t=pd.concat([run(k,signal(k,"R1",rng)) for _ in range(200)])
            else: t=run(k,signal(k,rule))
            allt.append(t); print(rule,s,st(t))
        print(rule,"POOL",st(pd.concat(allt)),"\n")
