"""勝ちトレーダーのエントリー/イグジット条件を4h足特徴量から逆算"""
import sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data/hl"
E = pd.read_csv(D/"episodes.csv", parse_dates=["open","close"])
def feats(c):
    f = D/"candles"/f"{c.replace(':','_')}_4h.csv"
    if not f.exists(): return None
    k = pd.read_csv(f, parse_dates=["t"]).set_index("t")
    x = pd.DataFrame(index=k.index)
    tr = pd.concat([k.h-k.l,(k.h-k.c.shift()).abs(),(k.l-k.c.shift()).abs()],axis=1).max(axis=1)
    x["atr"] = tr.rolling(14).mean()/k.c
    for n,nm in [(6,"24h"),(18,"3d"),(42,"7d"),(120,"20d")]:
        hi, lo = k.h.rolling(n).max(), k.l.rolling(n).min()
        x["pos"+nm] = (k.c-lo)/(hi-lo)           # レンジ内位置 0=安値 1=高値
        x["ret"+nm] = k.c/k.c.shift(n)-1
    x["ema20"] = k.c/k.c.ewm(span=20).mean()-1
    x["ema50"] = k.c/k.c.ewm(span=50).mean()-1
    x["c"] = k.c; x["h"]=k.h; x["l"]=k.l
    return x
FE = {}
def addr_feats(prefix):
    e = E[E.addr.str.startswith(prefix)].copy(); rows=[]
    for _, r in e.iterrows():
        if r.coin not in FE: FE[r.coin] = feats(r.coin)
        x = FE[r.coin]
        if x is None: continue
        t0 = r.open.floor("4h") - pd.Timedelta("4h")      # 直前の確定足
        if t0 not in x.index or pd.isna(x.loc[t0,"pos20d"]): continue
        f = x.loc[t0].copy(); s = r.side
        for nm in ["24h","3d","7d","20d"]:
            f["ret"+nm]*=s
            if s<0: f["pos"+nm] = 1-f["pos"+nm]
        f["ema20"]*=s; f["ema50"]*=s
        # MFE/MAE と出口
        w = x.loc[r.open.floor("4h"): r.close.floor("4h")]
        if len(w)==0: continue
        p0 = f["c"]
        mfe = ((w.h/p0-1) if s>0 else (1-w.l/p0)).max()
        mae = ((w.l/p0-1) if s>0 else (1-w.h/p0)).min()
        pexit = x.loc[r.close.floor("4h"),"c"] if r.close.floor("4h") in x.index else np.nan
        ret = (pexit/p0-1)*s
        rows.append(dict(coin=r.coin, side=s, hold=r.hold_h, pnl=r.pnl, ret=ret, mfe=mfe, mae=mae,
                         giveback=(mfe-ret)/f["atr"], mfe_atr=mfe/f["atr"], mae_atr=mae/f["atr"],
                         **{k:f[k] for k in ["atr","pos24h","pos3d","pos7d","pos20d","ret24h","ret3d","ret7d","ret20d","ema20","ema50"]}))
    return pd.DataFrame(rows)
def baseline():
    b=[]
    for c,x in FE.items():
        if x is None: continue
        y=x.dropna()
        for s in (1,-1):
            z=pd.DataFrame({"pos3d": y.pos3d if s>0 else 1-y.pos3d, "pos20d": y.pos20d if s>0 else 1-y.pos20d,
                            "ret3d":y.ret3d*s,"ret7d":y.ret7d*s,"ema50":y.ema50*s})
            b.append(z)
    return pd.concat(b)
if __name__=="__main__":
    for p in sys.argv[1:]:
        a = addr_feats(p); a.to_csv(D/f"logic_{p}.csv", index=False)
        print(f"\n=== {p}  n={len(a)}  long率={(a.side>0).mean():.0%}")
        q = lambda s: f"{s.quantile(.25):+.2f}/{s.median():+.2f}/{s.quantile(.75):+.2f}"
        for k in ["pos24h","pos3d","pos7d","pos20d","ret3d","ret7d","ret20d","ema20","ema50","atr"]:
            print(f" {k:7s} Q1/med/Q3 {q(a[k])}")
        print(" 自分方向の20dレンジ上位(>0.8)比率", f"{(a.pos20d>0.8).mean():.0%}", " 下位(<0.2)", f"{(a.pos20d<0.2).mean():.0%}")
        print(" EMA50の自分側", f"{(a.ema50>0).mean():.0%}", " 3d順行", f"{(a.ret3d>0).mean():.0%}")
        print(" hold h", q(a.hold), " MFE/ATR", q(a.mfe_atr), " MAE/ATR", q(a.mae_atr), " giveback/ATR", q(a.giveback))
        w=a[a.pnl>0]; l=a[a.pnl<=0]
        print(f" 勝ち n={len(w)} hold中央{w.hold.median():.1f}h MAE/ATR中央{w.mae_atr.median():.2f} | 負け n={len(l)} hold中央{l.hold.median():.1f}h MAE/ATR中央{l.mae_atr.median():.2f}")
    b=baseline(); print("\n[baseline全足] pos20d>0.8", f"{(b.pos20d>0.8).mean():.0%}", "<0.2", f"{(b.pos20d<0.2).mean():.0%}", "ema50>0", f"{(b.ema50>0).mean():.0%}", "ret3d>0", f"{(b.ret3d>0).mean():.0%}")
