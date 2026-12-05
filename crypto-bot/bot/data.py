"""bitbank 公開API からローソク足を取得し、CSV にキャッシュする。

API: https://public.bitbank.cc/{pair}/candlestick/{type}/{YYYY or YYYYMMDD}
  - 4hour / 8hour / 12hour / 1day / 1week / 1month : 年単位 (YYYY)
  - 1min / 5min / 15min / 30min / 1hour            : 日単位 (YYYYMMDD)
認証不要。APIキーは使わない。
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://public.bitbank.cc"
YEARLY = {"4hour", "8hour", "12hour", "1day", "1week", "1month"}
DAILY = {"1min", "5min", "15min", "30min", "1hour"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# bars per year (暗号資産は 24/365)
BARS_PER_YEAR = {
    "1min": 525600, "5min": 105120, "15min": 35040, "30min": 17520,
    "1hour": 8760, "4hour": 2190, "8hour": 1095, "12hour": 730,
    "1day": 365, "1week": 52, "1month": 12,
}


def _get(url: str, retries: int = 4) -> list:
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 404:  # 上場前の期間など: データなし
                return []
            r.raise_for_status()
            j = r.json()
            if j.get("success") != 1:
                raise RuntimeError(f"API error: {j}")
            return j["data"]["candlestick"][0]["ohlcv"]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed: {url}: {last}")


def _to_df(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "ts"])
    df[["open", "high", "low", "close", "volume"]] = df[
        ["open", "high", "low", "close", "volume"]].astype(float)
    df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
    df.index.name = "time"
    return df


def fetch_remote(pair: str, timeframe: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    if timeframe in YEARLY:
        keys = [str(y) for y in range(start.year, end.year + 1)]
    elif timeframe in DAILY:
        n = (end - start).days + 1
        keys = [(start + dt.timedelta(days=i)).strftime("%Y%m%d") for i in range(n)]
    else:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    frames = []
    for k in keys:
        frames.append(_to_df(_get(f"{BASE}/{pair}/candlestick/{timeframe}/{k}")))
        time.sleep(0.15)  # 公開APIへの負荷配慮
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def load(pair: str = "btc_jpy", timeframe: str = "1day",
         start: str = "2017-06-01", end: str | None = None,
         refresh: bool = False) -> pd.DataFrame:
    """キャッシュ優先でローソク足を返す。出来高0の足（初期の非流動期間）は除外。

    最終（未確定）足は除外する: 確定足のみでシグナルを出すため。
    """
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{pair}_{timeframe}.csv"
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")

    cached = None
    if path.exists() and not refresh:
        cached = pd.read_csv(path, index_col="time", parse_dates=["time"])
        if cached.index.tz is None:
            cached.index = cached.index.tz_localize("UTC")

    need_from = s.date()
    if cached is not None and len(cached):
        if cached.index[0] <= s + pd.Timedelta(days=7):
            # 末尾の年(日)から再取得して追記
            last = cached.index[-1]
            need_from = (last - pd.Timedelta(days=1)).date()
        else:
            cached = None

    if cached is None or need_from <= e.date():
        fresh = fetch_remote(pair, timeframe, need_from, e.date())
        df = fresh if cached is None else pd.concat([cached, fresh])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.index.name = "time"
        df.to_csv(path)
    else:
        df = cached

    df = df[(df.index >= s) & (df.index <= e)]
    df = df[df["volume"] > 0]
    # 未確定足を落とす
    step = df.index.to_series().diff().median()
    if len(df) and df.index[-1] + step > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return df


def fetch_ticker(pair: str = "btc_jpy") -> dict:
    r = requests.get(f"{BASE}/{pair}/ticker", timeout=20)
    r.raise_for_status()
    j = r.json()
    if j.get("success") != 1:
        raise RuntimeError(f"API error: {j}")
    d = j["data"]
    return {k: float(d[k]) for k in ("last", "buy", "sell", "high", "low", "vol")} | {
        "timestamp": int(d["timestamp"])}
