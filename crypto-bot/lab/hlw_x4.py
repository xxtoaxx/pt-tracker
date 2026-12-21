import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import *
def run_lim(k, off=0.1, cost=0.0006, maxb=42):
    c,h,l,o,a=k.close.values,k.high.values,k.low.values,k.open.values,k.atr.values; n=len(k)
    sig=c>k.dh.values; T=[]; i=0
    while i<n-2:
        if not sig[i]: i+=1; continue
        lim=c[i]-off*a[i]; j=i+1
        if l[j]>lim: i+=1; continue          # 約定せず
        p0=min(lim,o[j]); stop=p0-a[i]; best=max(p0,h[j]) ; px=None; j+=1
        while j<n:
            if l[j]<=stop: px=min(stop,o[j]); break
            best=max(best,h[j]); stop=max(stop,best-2*a[i])
            if j-i>=maxb: px=c[j]; break
            j+=1
        if px is None: break
        T.append((k.index[i],px/p0-1-cost,j-i)); i=j+1
    return pd.DataFrame(T,columns=["t","r","bars"])
P={s:prep(load_bb(str(D/f"{s}_jpy_4hour.csv")),120) for s in ("btc","eth","xrp")}
for nm,f in [("成行 cost0.10%",lambda k:run(k,1,0.001)),("成行 cost0.06%(HL taker)",lambda k:run(k,1,0.0006)),
             ("指値 -0.1ATR cost0.06%",lambda k:run_lim(k,0.1)),("指値 -0.3ATR cost0.06%",lambda k:run_lim(k,0.3))]:
    T=pd.concat([f(k) for k in P.values()]); T["t"]=pd.to_datetime(T.t)
    for p,m in [("dev",T.t<"2024-01-01"),("hold",T.t>="2024-01-01")]:
        r=T[m].r; print(f"{nm:24s} {p}: n={len(r)} mean={r.mean()*100:+.3f}% t={r.mean()/r.std()*np.sqrt(len(r)):+.2f} 合計{r.sum()*100:+.0f}%")
