import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import prep, run
import numpy as np, pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data/hl/candles"
rng=np.random.default_rng(5); A,B=[],[]
for c in "BTC ETH SOL XRP DOGE BNB ADA LINK AVAX LTC SUI HYPE".split():
    k=pd.read_csv(D/f"{c}_4h.csv",parse_dates=["t"]).set_index("t").rename(columns=dict(o="open",h="high",l="low",c="close"))
    k=k.iloc[:1500].pipe(lambda x:x) if False else k
    k=prep(k,120); t=run(k,1,0.001); t["coin"]=c; A.append(t)
    rate=max(len(t),1)/len(k)*3
    for _ in range(20):
        k2=k.copy(); k2["dh"]=-np.inf; B.append(run(k2,1,0.001,filt=rng.random(len(k2))<rate))
    print(f"{c:5s} n={len(t):3d} mean={t.r.mean()*100:+.2f}%")
T=pd.concat(A); RN=pd.concat(B)
print(f"C10 POOL breakout n={len(T)} {T.r.mean()*100:+.3f}% t={T.r.mean()/T.r.std()*np.sqrt(len(T)):+.2f} | random {RN.r.mean()*100:+.3f}% | 上乗せ t≈{(T.r.mean()-RN.r.mean())/(T.r.std()/np.sqrt(len(T))):+.2f}")
