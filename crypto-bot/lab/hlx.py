import numpy as np, pandas as pd, glob, sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data/hl"
def panel():
    C,V,H,L,O={}, {}, {}, {}, {}
    for f in glob.glob(str(D/"d1/*.csv")):
        d=pd.read_csv(f); d.index=pd.to_datetime(d.t,unit="ms").dt.normalize(); n=Path(f).stem
        C[n]=d.c; V[n]=d.v*d.c; H[n]=d.h; L[n]=d.l; O[n]=d.o
    P={k:pd.DataFrame(v).sort_index() for k,v in dict(c=C,v=V,h=H,l=L,o=O).items()}
    return P
P=panel(); C=P["c"]; R=C.pct_change(fill_method=None).clip(-0.9,3)
liq=P["v"].rolling(30,min_periods=20).mean()
top=liq.rank(axis=1,ascending=False)<=40
def xs(sig, q=0.2, cost=0.0005, ls=True, freq=7):
    """週次: sig上位q ロング/下位q ショート 等金額, 翌日から保有"""
    W=pd.DataFrame(0.0,index=C.index,columns=C.columns); w=None
    for i,t in enumerate(C.index):
        if i%freq==0:
            s=sig.loc[t].where(top.loc[t]).dropna()
            if len(s)>=10:
                k=max(1,int(len(s)*q)); s=s.sort_values()
                w=pd.Series(0.0,index=C.columns); w[s.index[-k:]]=0.5/k if ls else 1/k
                if ls: w[s.index[:k]]=-0.5/k
            else: w=pd.Series(0.0,index=C.columns)
        if w is not None: W.loc[t]=w
    Wl=W.shift(1).fillna(0)
    pr=(Wl*R.fillna(0)).sum(axis=1); to=(W-W.shift(1)).abs().sum(axis=1).shift(1).fillna(0)
    return (pr-to*cost)[top.sum(axis=1).shift(1)>=10], W
def rep(r,name):
    out=[]
    for nm,m in [("dev",r.index<"2025-07-01"),("hold",r.index>="2025-07-01")]:
        x=r[m]; t=x.mean()/x.std()*np.sqrt(len(x)); out.append(f"{nm}: {x.index[0]:%Y-%m}~ 年率{x.mean()*365:+.0%} SR{x.mean()/x.std()*np.sqrt(365):+.2f} t={t:+.2f}")
    print(f"{name:28s}"," | ".join(out))
if __name__=="__main__":
    print("universe>=10 from", top.sum(axis=1)[top.sum(axis=1)>=10].index[0])
    rep(xs(C/C.shift(28)-1)[0],"C1 XSmom 28d")
    rep(xs(-(C/C.shift(7)-1))[0],"C2 XSrev 7d")
    # 参考(試行に数えるがholdout判断対象外): ロングのみ
    rep(xs(C/C.shift(28)-1,ls=False)[0],"ref C1 long-only")
    rep(R["BTC"].dropna(),"ref BTC B&H")
