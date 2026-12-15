"""米国株の5分足（Tiingo IEX、通常取引時間のみ）を四半期ごとに取得してキャッシュする。

1回の取得は最大1万本までなので、四半期（約4,900本）ずつ取る。無料枠は1時間あたりの回数に上限があるので、
429（回数超過）が返ったらそこで止める（再試行で回避しない）。
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent.parent / "data" / "intraday"
URL = "https://api.tiingo.com/iex/{s}/prices"


def quarters(y0: int, y1: int):
    for y in range(y0, y1 + 1):
        for q0, q1 in (("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")):
            yield f"{y}-{q0}", f"{y}-{q1}"


def fetch(sym: str, y0: int = 2023, y1: int = 2025) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for a, b in quarters(y0, y1):
        path = CACHE / f"{sym}_{a}.csv"
        if not path.exists():
            r = requests.get(URL.format(s=sym.lower()), timeout=120, params={
                "startDate": a, "endDate": b, "resampleFreq": "5min",
                "columns": "open,high,low,close,volume"})
            if r.status_code == 429 or "allocation" in r.text[:200]:
                raise RuntimeError(f"{sym} {a}: Tiingo の回数上限。1時間後に再実行してください")
            r.raise_for_status()
            df = pd.DataFrame(r.json())
            if df.empty:
                df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            df.to_csv(path, index=False)
            time.sleep(1.0)
        frames.append(pd.read_csv(path))
    d = pd.concat(frames)
    d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_convert("America/New_York")
    d = d.drop_duplicates("date").set_index("date").sort_index().astype(float)
    t = d.index.time
    return d[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        try:
            d = fetch(s)
            print(s, d.index[0], d.index[-1], len(d), "days", d.index.normalize().nunique())
        except RuntimeError as e:
            print(e)
            break
