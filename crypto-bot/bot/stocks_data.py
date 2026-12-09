"""株・ETF の日足（配当・分割調整済み OHLC）を Tiingo から取得してキャッシュする。

認証: Tiingo API トークンは実行環境のネットワーク設定でヘッダに注入される想定。
      手元で使う場合は環境変数 TIINGO_TOKEN を設定する。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.tiingo.com/tiingo/daily"
CACHE = Path(__file__).resolve().parent.parent / "data" / "stocks"

UNIVERSE = {
    # 指数・資産クラスETF（長期履歴、銘柄選択バイアスが小さい）
    "index": ["SPY", "QQQ", "DIA", "IWM", "VT", "EFA", "EEM", "EWJ", "GLD", "SLV", "TLT", "VNQ"],
    # 現在の強い銘柄（後知恵で選んでいる = 生存者バイアスあり）
    "leaders": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "LLY",
                "COST", "NFLX", "AMD", "PLTR", "ALAB"],
    # かつての主役でその後失速した銘柄（バイアスの対照群）
    "fallen": ["INTC", "CSCO", "GE", "C", "BA", "PFE", "XOM", "IBM", "T", "WBA"],
}


def _headers() -> dict:
    tok = os.environ.get("TIINGO_TOKEN")
    return {"Authorization": f"Token {tok}"} if tok else {}


def load(symbol: str, refresh: bool = False, start: str = "1990-01-01") -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{symbol}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col="date", parse_dates=["date"])
        return df
    last_err = None
    for i in range(4):
        r = requests.get(f"{BASE}/{symbol}/prices", params={"startDate": start},
                         headers=_headers(), timeout=60)
        if r.status_code == 200:
            break
        if r.status_code == 429:  # 時間あたり上限: リトライせず即終了（枠を浪費しない）
            raise RuntimeError(f"{symbol}: Tiingo rate limit (429). 1時間後に再実行してください")
        last_err = f"{r.status_code} {r.text[:200]}"
        time.sleep(5 * (i + 1))
    else:
        raise RuntimeError(f"{symbol}: {last_err}")
    raw = pd.DataFrame(r.json())
    df = pd.DataFrame({
        "open": raw["adjOpen"], "high": raw["adjHigh"], "low": raw["adjLow"],
        "close": raw["adjClose"], "volume": raw["adjVolume"],
    })
    df.index = pd.to_datetime(raw["date"]).dt.tz_localize(None)
    df.index.name = "date"
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df.to_csv(path)
    return df


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "D":
        return df
    rule = {"W": "W-FRI", "M": "ME", "Y": "YE"}[tf]
    out = df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                 "close": "last", "volume": "sum"})
    return out.dropna(subset=["open"])


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    out = {}
    for group, syms in UNIVERSE.items():
        for s in syms:
            try:
                out[s] = load(s, refresh)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] {s}: {e}")
            time.sleep(0.3)
    return out


def group_of(symbol: str) -> str:
    for g, syms in UNIVERSE.items():
        if symbol in syms:
            return g
    return "other"
