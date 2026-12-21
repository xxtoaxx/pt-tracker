import json, sys, time, requests, pandas as pd, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]/"data/hl"; URL="https://api.hyperliquid.xyz/info"
def info(b):
    for k in range(6):
        r=requests.post(URL,json=b,timeout=60)
        if r.status_code==429: time.sleep(10*(k+1)); continue
        r.raise_for_status(); time.sleep(0.7); return r.json()
    return None
if sys.argv[1]=="pf":
    d=pd.read_csv(H/"lb.csv"); d=d[d.allTime_vlm>=1e7]
    s=d.sample(n=min(800,len(d)),random_state=42); s.to_csv(H/"w1_sample.csv",index=False)
    (H/"pfw").mkdir(exist_ok=True)
    for i,a in enumerate(s.addr):
        f=H/"pfw"/f"{a}.json"
        if f.exists(): continue
        x=info({"type":"portfolio","user":a})
        if x is not None: f.write_text(json.dumps(x))
        if i%50==0: print(i,flush=True)
    print("done")
else:
    (H/"fillsw").mkdir(exist_ok=True)
    for a in open(sys.argv[2]).read().split():
        f=H/"fillsw"/f"{a}.json"
        if f.exists(): continue
        out,st=[],int(pd.Timestamp("2026-06-01").timestamp()*1000)
        while True:
            x=info({"type":"userFillsByTime","user":a,"startTime":st,"aggregateByTime":True})
            if not x: break
            out+=x; mx=max(i["time"] for i in x)
            if len(x)<2000: break
            st=mx+1
        f.write_text(json.dumps(out)); print(a,len(out),flush=True)
