"""Hyperliquid 公開 info API（公式ドキュメント記載: portfolio / userFillsByTime）で勝者候補の履歴を取得。"""
import json, sys, time
from pathlib import Path
import pandas as pd, requests
H = Path(__file__).resolve().parent.parent / "data" / "hl"
URL = "https://api.hyperliquid.xyz/info"
def info(body):
    for k in range(5):
        r = requests.post(URL, json=body, timeout=60)
        if r.status_code == 429:
            time.sleep(10 * (k + 1)); continue
        r.raise_for_status(); time.sleep(0.6); return r.json()
    raise RuntimeError("429")
if sys.argv[1] == "portfolio":
    d = pd.read_csv(H / "lb.csv")
    d["turn"] = d.allTime_vlm / d.av.clip(lower=1)
    c = d[(d.av >= 1e5) & (d.allTime_pnl > 1e6) & (d.allTime_roi >= 0.3) & (d.turn.between(20, 3000))].sort_values("allTime_pnl", ascending=False).head(int(sys.argv[2]))
    c.to_csv(H / "cand.csv", index=False)
    (H / "pf").mkdir(exist_ok=True)
    for a in c.addr:
        f = H / "pf" / f"{a}.json"
        if not f.exists():
            f.write_text(json.dumps(info({"type": "portfolio", "user": a})))
    print("portfolio", len(c))
else:  # fills
    (H / "fills").mkdir(exist_ok=True)
    for a in sys.argv[2:]:
        f = H / "fills" / f"{a}.json"
        if f.exists():
            continue
        out, start = [], 0
        while True:
            x = info({"type": "userFillsByTime", "user": a, "startTime": start, "aggregateByTime": True})
            if not x:
                break
            out += x
            mx = max(i["time"] for i in x)
            if len(x) < 2000 or mx < start:
                break
            start = mx + 1
        f.write_text(json.dumps(out)); print(a, len(out), flush=True)
