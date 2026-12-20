import sys, glob; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import *
STK=[Path(f).stem for f in glob.glob(str(D/"stocks"/"*.csv"))]
BB=sorted(glob.glob(str(D/"*_jpy_1day.csv")))
fxd=load_fx("1D"); fx4=load_fx("4h")
fxd.to_csv(D/"histdata/usdjpy_1d.csv"); fx4.to_csv(D/"histdata/usdjpy_4h.csv")
for N,maxb,tag in [(120,42,"T1 N120/max42"),(20,10,"T2 N20/max10")]:
    for side in (1,-1):
        S=pd.concat([run(prep(load_stock(s),N),side,0.0005,maxb) for s in STK])
        C=pd.concat([run(prep(load_bb(f),N),side,0.001,maxb) for f in BB])
        F=run(prep(fxd,N),side,0.0001,maxb)
        sd="L" if side>0 else "S"
        summ(S,f"{tag} {sd} 米株ETF日足"); summ(C,f"{tag} {sd} 暗号日足"); summ(F,f"{tag} {sd} USDJPY日足")
for side in (1,-1):
    summ(run(prep(fx4,120),side,0.0001),f"T3 R3 {'L' if side>0 else 'S'} USDJPY 4h")
# T5 局面フィルタ (4h 暗号3銘柄 + 日足各市場 N20)
print("--- T5 regime filters (long) ---")
for nm,ks,cost,N,maxb in [("暗号4h(BTC/ETH/XRP)",[load_bb(str(D/f"{s}_jpy_4hour.csv")) for s in ("btc","eth","xrp")],0.001,120,42),
                          ("米株ETF日足N20",[load_stock(s) for s in STK],0.0005,20,10),
                          ("USDJPY4h",[fx4],0.0001,120,42)]:
    P=[prep(k,N) for k in ks]
    summ(pd.concat([run(p,1,cost,maxb) for p in P]),f"{nm} 全部")
    summ(pd.concat([run(p,1,cost,maxb,filt=(p.close>p.ma200).values) for p in P]),f"{nm} MA200上のみ")
    summ(pd.concat([run(p,1,cost,maxb,filt=(p.volrank>0.5).values) for p in P]),f"{nm} 高ボラのみ")
    summ(pd.concat([run(p,1,cost,maxb,filt=(p.volrank<=0.5).values) for p in P]),f"{nm} 低ボラのみ")
