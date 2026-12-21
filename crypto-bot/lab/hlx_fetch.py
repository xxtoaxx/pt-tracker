import sys, time, requests, pandas as pd
from pathlib import Path
URL="https://api.hyperliquid.xyz/info"; O=Path(__file__).resolve().parents[1]/"data/hl"
def info(b):
    for k in range(6):
        r=requests.post(URL,json=b,timeout=60)
        if r.status_code==429: print("429",flush=True); time.sleep(10*(k+1)); continue
        r.raise_for_status(); time.sleep(0.5); return r.json()
    raise RuntimeError
u=info({"type":"meta"})["universe"]; names=[x["name"] for x in u]
if sys.argv[1]=="daily":
    (O/"d1").mkdir(exist_ok=True)
    for c in names:
        x=info({"type":"candleSnapshot","req":{"coin":c,"interval":"1d","startTime":0,"endTime":int(time.time()*1000)}})
        if x: pd.DataFrame(x)[["t","o","h","l","c","v"]].to_csv(O/"d1"/f"{c}.csv",index=False)
    print("daily done",len(names))
elif sys.argv[1]=="funding":
    (O/"fund").mkdir(exist_ok=True)
    import pandas as _p
    lq={c:(_p.read_csv(O/"d1"/f"{c}.csv").eval("v*c").tail(400).mean() if (O/"d1"/f"{c}.csv").exists() else 0) for c in names}
    names=sorted(names,key=lambda c:-lq[c])[:80]
    for c in names:
        f=O/"fund"/f"{c}.csv"
        if f.exists(): continue
        out,st=[],0
        while True:
            x=info({"type":"fundingHistory","coin":c,"startTime":st})
            if not x: break
            out+=x; mx=max(i["time"] for i in x)
            if len(x)<500: break
            st=mx+1
        if out: pd.DataFrame(out)[["time","fundingRate"]].to_csv(f,index=False)
        print(c,len(out),flush=True)
