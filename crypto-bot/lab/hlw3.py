"""W3: A期ROI上位10% vs 下位10% の行動比較 (B期 fills, 記述統計)"""
import json, numpy as np, pandas as pd
from pathlib import Path
H=Path(__file__).resolve().parents[1]/"data/hl"; B0=pd.Timestamp("2026-07-01").value//10**6
w1=pd.read_csv(H/"w1.csv").set_index("addr")
MAJ={"BTC","ETH","SOL","XRP","BNB","DOGE","HYPE"}
def cls(c): return "株/商品(HIP-3)" if ":" in c else ("主要暗号" if c in MAJ else "アルト/ミーム")
def k24(c,t):
    f=H/"candles"/f"{c.replace(':','_')}_1h.csv"
    if not f.exists(): return None
    s=pd.read_csv(f,parse_dates=["t"]).set_index("t").c; return s
KC={}
def prof(a):
    x=[f for f in json.load(open(H/"fillsw"/f"{a}.json")) if f["time"]>=B0]
    if len(x)<20: return None
    d=pd.DataFrame(x); d["px"]=d.px.astype(float); d["sz"]=d.sz.astype(float); d["sp"]=d.startPosition.astype(float)
    d["ntl"]=d.px*d.sz; d["pnl"]=d.closedPnl.astype(float); d["fee"]=d.fee.astype(float); d["t"]=pd.to_datetime(d.time,unit="ms")
    d=d[~d.coin.str.startswith("@")]
    eps=[]; 
    for c,g in d.sort_values("time").groupby("coin"):
        pos=0.0; st=None; pnl=0; side=0; mx=0; adds=0
        for _,f in g.iterrows():
            sgn=1 if f.side=="B" else -1; new=f.sp+sgn*f.sz
            if abs(f.sp)<1e-12 and abs(new)>1e-12: st=f.t; pnl=0; side=np.sign(new); p0=f.px; adds=0
            elif st is not None and abs(new)>abs(f.sp) and np.sign(new)==side: adds+=1
            pnl+=f.pnl-f.fee
            if st is not None and (abs(new)<1e-9 or np.sign(new)!=side):
                eps.append(dict(coin=c,open=st,close=f.t,side=side,pnl=pnl,adds=adds,p0=p0,hold=(f.t-st).total_seconds()/3600)); st=None
    e=pd.DataFrame(eps)
    if len(e)<5: return None
    # エントリー前24hの値動き(順張り/逆張り)
    pre=[]
    for _,r in e.iterrows():
        if r.coin not in KC: KC[r.coin]=k24(r.coin,None)
        s=KC[r.coin]
        if s is None: pre.append(np.nan); continue
        s0=s[:r.open.floor("1h")]
        pre.append(r.side*(s0.iloc[-1]/s0.iloc[-25]-1) if len(s0)>25 else np.nan)
    e["pre24"]=pre
    w=e[e.pnl>0]; l=e[e.pnl<=0]
    gross=d.pnl.sum()
    return dict(addr=a, fills=len(d), 日次約定=len(d)/max(1,(d.t.max()-d.t.min()).days),
        maker率=(~d.crossed).mean(), 手数料対粗利=d.fee.sum()/max(abs(gross),1),
        ロング率=(e.side>0).mean(), 勝率=(e.pnl>0).mean(), 損益比=(w.pnl.mean()/-l.pnl.mean()) if len(w) and len(l) and l.pnl.mean()<0 else np.nan,
        保有中央h=e.hold.median(), 勝ち保有h=w.hold.median() if len(w) else np.nan, 負け保有h=l.hold.median() if len(l) else np.nan,
        ナンピン率=(e.adds>0).mean(), 順張り率=(e.pre24>0).mean(),
        主要暗号率=(e.coin.map(cls)=="主要暗号").mean(), 株商品率=(e.coin.map(cls)=="株/商品(HIP-3)").mean(), アルト率=(e.coin.map(cls)=="アルト/ミーム").mean(),
        銘柄数=e.coin.nunique(), 上位1割エピソード利益寄与=(e.pnl.sort_values(ascending=False).head(max(1,len(e)//10)).sum()/max(e.pnl[e.pnl>0].sum(),1)),
        最大損失対口座=-e.pnl.min()/max(w1.loc[a,"avb"],1), 平均建玉対口座=d.ntl.median()/max(w1.loc[a,"avb"],1))
R=[]
for tag in ("top","bot"):
    for a in open(H/f"w2_{tag}.txt").read().split():
        p=prof(a)
        if p: p["grp"]=tag; R.append(p)
P=pd.DataFrame(R); P.to_csv(H/"w3.csv",index=False)
print(P.groupby("grp").median(numeric_only=True).T.round(3).to_string())
print(P.groupby("grp").size())
