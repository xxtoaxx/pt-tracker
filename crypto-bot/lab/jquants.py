"""J-Quants V2 日足取得（APIキーはネットワーク設定でヘッダ注入）。Free: 1分5リクエスト。
python -m lab.jquants codes 13210 13060 ...   銘柄別
python -m lab.jquants dates                   営業日ごとに全銘柄
"""
import sys, time, json
from pathlib import Path
import pandas as pd, requests

B = "https://api.jquants.com/v2"
OUT = Path(__file__).resolve().parent.parent / "data" / "jq"
OUT.mkdir(parents=True, exist_ok=True)


def get(path, params):
    rows, key = [], None
    while True:
        p = dict(params, **({"pagination_key": key} if key else {}))
        for _ in range(5):
            r = requests.get(B + path, params=p, timeout=60)
            time.sleep(12.5)  # 5/分を守る
            if r.status_code == 429:
                time.sleep(60); continue
            r.raise_for_status(); break
        j = r.json()
        rows += j.get("data", [])
        key = j.get("pagination_key")
        if not key:
            return rows


if sys.argv[1] == "codes":
    for c in sys.argv[2:]:
        f = OUT / f"{c}.csv"
        if f.exists():
            continue
        pd.DataFrame(get("/equities/bars/daily", {"code": c})).to_csv(f, index=False)
        print(c, "ok", flush=True)
else:
    d = pd.read_csv(OUT / "13060.csv").Date
    for dt in d:
        f = OUT / "all" / f"{dt}.csv"
        f.parent.mkdir(exist_ok=True)
        if f.exists():
            continue
        pd.DataFrame(get("/equities/bars/daily", {"date": dt})).to_csv(f, index=False)
        print(dt, flush=True)
