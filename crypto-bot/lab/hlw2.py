"""W2/W2b: 後知恵なしで選んだ勝者(A期ROI上位)/敗者(下位)の新規建てを1時間遅れでコピー/逆張り"""
import json, numpy as np, pandas as pd
from pathlib import Path
H=Path(__file__).resolve().parents[1]/"data/hl"; B0=pd.Timestamp("2026-07-01")
K={}
def candles(c):
    if c not in K:
        f=H/"candles"/f"{c.replace(':','_')}_1h.csv"
        K[c]=pd.read_csv(f,parse_dates=["t"]).set_index("t").c if f.exists() else None
    return K[c]
def entries(tag):
    rows=[]
    for a in open(H/f"w2_{tag}.txt").read().split():
        for f in json.load(open(H/"fillsw"/f"{a}.json")):
            t=pd.to_datetime(f["time"],unit="ms")
            if t>=B0 and float(f["startPosition"])==0 and f["dir"] in("Open Long","Open Short"):
                rows.append(dict(addr=a,coin=f["coin"],t=t,side=1 if f["dir"]=="Open Long" else -1,ntl=float(f["px"])*float(f["sz"])))
    e=pd.DataFrame(rows)
    # 同一口座・同一銘柄の1時間内の重複建てを1件に
    e["hr"]=e.t.dt.floor("1h"); e=e.drop_duplicates(["addr","coin","hr"])
    return e
def evalr(e, sign, cost=0.001):
    out=[]
    for _,r in e.iterrows():
        c=candles(r.coin)
        if c is None: continue
        t1=r.hr+pd.Timedelta("2h")          # 建て時刻の次の確定足 + 1時間遅延
        if t1 not in c.index: continue
        i=c.index.get_loc(t1); p0=c.iloc[i]
        d={"addr":r.addr,"coin":r.coin,"t":r.t}
        for h in (1,4,24,72):
            d[f"r{h}"]=sign*r.side*(c.iloc[i+h]/p0-1)-cost if i+h<len(c) else np.nan
        # 遅延の影響(建て価格→1h後に乗るまでに逃した分)
        j=c.index.get_loc(r.hr) if r.hr in c.index else None
        d["miss"]=r.side*(p0/c.iloc[j]-1) if j is not None else np.nan
        out.append(d)
    return pd.DataFrame(out)
def rep(x,name):
    print(f"\n{name}: n={len(x)} 口座数={x.addr.nunique()} 1h遅延で逃した値幅 中央{x.miss.median()*100:+.2f}%")
    for h in (1,4,24,72):
        s=x[f"r{h}"].dropna(); g=x.groupby("addr")[f"r{h}"].mean().dropna()
        print(f"  {h:3d}h後: 平均{s.mean()*100:+.3f}% t={s.mean()/s.std()*np.sqrt(len(s)):+.2f} 勝率{(s>0).mean():.0%} | 口座平均の平均{g.mean()*100:+.3f}% 口座t={g.mean()/g.std()*np.sqrt(len(g)):+.2f} (口座の{(g>0).mean():.0%}がプラス)")
top=entries("top"); bot=entries("bot")
rep(evalr(top,+1),"W2 勝者コピー"); rep(evalr(bot,-1),"W2b 敗者の逆張り")
evalr(top,+1).to_csv(H/"w2_top_eval.csv",index=False); evalr(bot,-1).to_csv(H/"w2_bot_eval.csv",index=False)
