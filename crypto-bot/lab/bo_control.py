import sys, glob; sys.path.insert(0, __import__("os").path.dirname(__file__))
from bo_study import *
STK=[Path(f).stem for f in glob.glob(str(D/"stocks"/"*.csv"))]
def ctrl(P, cost, maxb, reps=20, filt=None):
    """同じ出口・同じ頻度でランダムにロング → ブレイクアウトの上乗せ分を測る"""
    real=pd.concat([run(p,1,cost,maxb,filt=None if filt is None else filt(p)) for p in P])
    rate=len(real)/sum(len(p) for p in P)*1.0
    rng=np.random.default_rng(1); ms=[]
    for _ in range(reps):
        R=[]
        for p in P:
            f=rng.random(len(p))<rate*3   # 入れなかった時間を補正するため発生率を多めに
            p2=p.copy(); p2["dh"]=-np.inf   # 常に条件成立にして filt で乱数入場
            R.append(run(p2,1,cost,maxb,filt=f))
        ms.append(pd.concat(R).r.mean())
    ms=np.array(ms)
    return real.r.mean(), ms.mean(), ms.std(), (real.r.mean()-ms.mean())/ (real.r.std()/np.sqrt(len(real)))
for nm,P,cost,maxb in [("暗号4h BTC/ETH/XRP N120",[prep(load_bb(str(D/f"{s}_jpy_4hour.csv")),120) for s in ("btc","eth","xrp")],0.001,42),
                      ("米株ETF日足 N20",[prep(load_stock(s),20) for s in STK],0.0005,10),
                      ("暗号日足 N20",[prep(load_bb(f),20) for f in glob.glob(str(D/"*_jpy_1day.csv"))],0.001,10),
                      ("USDJPY4h N120",[prep(pd.read_csv(D/"histdata/usdjpy_4h.csv",index_col=0,parse_dates=True),120)],0.0001,42)]:
    r,m,s,t=ctrl(P,cost,maxb)
    print(f"{nm:26s} ブレイク {r*100:+.3f}% / ランダム {m*100:+.3f}% (±{s*100:.3f}) → 上乗せ {(r-m)*100:+.3f}% t≈{t:+.2f}")
