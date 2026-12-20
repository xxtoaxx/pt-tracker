"""Hyperliquid 公開 candleSnapshot で4h/1h足を取得 -> data/hl/candles/{coin}_{iv}.csv"""
import sys, time, json, requests, pandas as pd
from pathlib import Path
URL = "https://api.hyperliquid.xyz/info"
O = Path(__file__).resolve().parents[1] / "data/hl/candles"; O.mkdir(parents=True, exist_ok=True)
iv = sys.argv[1]; coins = sys.argv[2:]
ms = {"1h": 3600e3, "4h": 4*3600e3, "1d": 86400e3}[iv]
now = int(time.time()*1000)
for c in coins:
    out, end = [], now
    for _ in range(4):
        st = int(end - 5000*ms)
        r = requests.post(URL, json={"type": "candleSnapshot", "req": {"coin": c, "interval": iv, "startTime": st, "endTime": end}}, timeout=60)
        if r.status_code == 429: time.sleep(15); continue
        x = r.json() if r.ok else []
        if not x: break
        out = x + out
        mn = min(i["t"] for i in x)
        if len(x) < 4900: break
        end = mn - 1; time.sleep(1)
    if not out: print(c, "none"); continue
    d = pd.DataFrame(out).drop_duplicates("t").sort_values("t")
    d = pd.DataFrame({"t": pd.to_datetime(d.t, unit="ms"), "o": d.o.astype(float), "h": d.h.astype(float),
                      "l": d.l.astype(float), "c": d.c.astype(float), "v": d.v.astype(float)})
    d.to_csv(O / f"{c.replace(':','_')}_{iv}.csv", index=False)
    print(c, len(d), d.t.iloc[0], d.t.iloc[-1]); time.sleep(1)
