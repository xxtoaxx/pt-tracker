import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from hlx import P, top, R, C, rep
import numpy as np, pandas as pd, glob
from pathlib import Path
F={}
for f in glob.glob(str(Path(__file__).resolve().parents[1]/"data/hl/fund/*.csv")):
    d=pd.read_csv(f); d.index=pd.to_datetime(d.time,unit="ms"); F[Path(f).stem]=d.fundingRate.resample("1D").sum()
F=pd.DataFrame(F).reindex(C.index)               # 日次funding合計(ロングが払う率)
cov=F.columns; print("funding coins",len(cov), "from", F.dropna(how="all").index[0])
tp=top[cov]&F.notna()
def xsf(sig, sign):
    W=pd.DataFrame(0.0,index=C.index,columns=cov); w=pd.Series(0.0,index=cov)
    for i,t in enumerate(C.index):
        if i%7==0:
            s=sig.loc[t].where(tp.loc[t]).dropna(); w=pd.Series(0.0,index=cov)
            if len(s)>=10:
                k=max(1,int(len(s)*0.2)); s=s.sort_values()
                w[s.index[-k:]]=0.5/k*sign; w[s.index[:k]]=-0.5/k*sign
        W.loc[t]=w
    Wl=W.shift(1).fillna(0)
    pr=(Wl*R[cov].fillna(0)).sum(axis=1) - (Wl*F.fillna(0)).sum(axis=1)   # ロングはfunding支払
    to=(W-W.shift(1)).abs().sum(axis=1).shift(1).fillna(0)
    return (pr-to*0.0005)[tp.sum(axis=1).shift(1)>=10]
sig=F.rolling(7,min_periods=5).mean()
rep(xsf(sig,-1),"C3 funding contrarian")
rep(xsf(sig,+1),"C4 funding carry(momentum)")
