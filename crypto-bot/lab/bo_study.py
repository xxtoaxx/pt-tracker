import numpy as np, pandas as pd, glob
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
def prep(k, N):
    k = k[["open","high","low","close"]].dropna().copy()
    tr = pd.concat([k.high-k.low,(k.high-k.close.shift()).abs(),(k.low-k.close.shift()).abs()],axis=1).max(axis=1)
    k["atr"] = tr.rolling(14).mean()
    k["dh"] = k.high.rolling(N).max().shift(); k["dl"] = k.low.rolling(N).min().shift()
    k["ma200"] = k.close.rolling(200).mean()
    ap = k.atr/k.close; k["volrank"] = ap.rolling(min(len(k)-1,1500), min_periods=200).rank(pct=True)
    return k.dropna(subset=["atr","dh"])
def run(k, side, cost, maxb=42, sl=1.0, trail=2.0, filt=None):
    c,h,l,a = k.close.values,k.high.values,k.low.values,k.atr.values; n=len(k)
    sig = (c > k.dh.values) if side>0 else (c < k.dl.values)
    if filt is not None: sig &= filt
    T=[]; i=0
    while i < n-1:
        if not sig[i]: i+=1; continue
        d=side; p0=c[i]; stop=p0-d*sl*a[i]; best=p0; j=i+1; px=None
        while j<n:
            if d>0:
                if l[j]<=stop: px=min(stop,k.open.values[j]); break
                best=max(best,h[j]); stop=max(stop,best-trail*a[i])
            else:
                if h[j]>=stop: px=max(stop,k.open.values[j]); break
                best=min(best,l[j]); stop=min(stop,best+trail*a[i])
            if j-i>=maxb: px=c[j]; break
            j+=1
        if px is None: break
        T.append((k.index[i], d*(px/p0-1)-cost, j-i)); i=j+1
    return pd.DataFrame(T, columns=["t","r","bars"])
def tstat(r): return r.mean()/r.std()*np.sqrt(len(r)) if len(r)>2 else np.nan
def summ(T, label):
    if len(T)==0: print(label,"n=0"); return
    T=T.copy(); T["t"]=pd.to_datetime(T.t); T["p"]=(T.t.dt.year//5)*5
    g=T.groupby("p").r.agg(["count","mean"])
    pos=(g["mean"]>0).mean()
    print(f"{label:38s} n={len(T):5d} mean={T.r.mean()*100:+.3f}% t={tstat(T.r):+.2f} win={(T.r>0).mean():.0%} | 5y窓プラス率{pos:.0%} | "+
          " ".join(f"{p}:{m*100:+.2f}({c})" for p,(c,m) in g.iterrows()))
def load_stock(s): return pd.read_csv(D/"stocks"/f"{s}.csv",parse_dates=["date"]).set_index("date")
def load_bb(f):
    k=pd.read_csv(f); k.index=pd.to_datetime(k.time,utc=True,format="mixed").dt.tz_localize(None); k=k[k.volume>0]; return k
def load_fx(rule):
    fs=sorted(glob.glob(str(D/"histdata"/"USDJPY_*.csv")))
    x=pd.concat(pd.read_csv(f,sep=";",header=None,names=["t","open","high","low","close","v"]) for f in fs)
    x["t"]=pd.to_datetime(x.t,format="%Y%m%d %H%M%S"); x=x.set_index("t").sort_index()
    x=x[~x.index.duplicated()]
    return x.resample(rule).agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
