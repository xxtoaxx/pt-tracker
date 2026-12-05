"""戦略 = 確定足 t の終値までの情報だけで「目標ポジション比率 (0〜1)」を返す関数。

ルール:
  * 返す Series の値 pos[t] は「足 t の確定直後に取るポジション」。
    バックテスト側で t→t+1 のリターンに適用する（先読みなし）。
  * 現物前提のためロングのみ (0=全額JPY, 1=全額BTC)。空売りはしない。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


# ---------- indicators ----------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _hold_state(enter: pd.Series, exit_: pd.Series) -> pd.Series:
    """enter で 1、exit で 0 になり、それ以外は前の状態を保持する。"""
    state = np.zeros(len(enter))
    cur = 0.0
    e, x = enter.to_numpy(), exit_.to_numpy()
    for i in range(len(state)):
        if cur == 0 and e[i]:
            cur = 1.0
        elif cur == 1 and x[i]:
            cur = 0.0
        state[i] = cur
    return pd.Series(state, index=enter.index)


# ---------- strategies ----------
def buy_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def sma_cross(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """トレンドフォロー: 短期SMA > 長期SMA でロング。"""
    c = df["close"]
    return (sma(c, fast) > sma(c, slow)).astype(float)


def ema_cross(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    c = df["close"]
    return (ema(c, fast) > ema(c, slow)).astype(float)


def donchian(df: pd.DataFrame, entry: int, exit: int) -> pd.Series:
    """ブレイクアウト: 過去 entry 本の高値更新で買い、過去 exit 本の安値割れで手仕舞い。"""
    hi = df["high"].rolling(entry).max().shift(1)
    lo = df["low"].rolling(exit).min().shift(1)
    return _hold_state(df["close"] > hi, df["close"] < lo)


def tsmom(df: pd.DataFrame, lookback: int) -> pd.Series:
    """時系列モメンタム: 過去 lookback 本のリターンが正ならロング。"""
    return (df["close"].pct_change(lookback) > 0).astype(float)


def trend_voltarget(df: pd.DataFrame, slow: int, vol_n: int, target: float,
                    bars_per_year: int = 365) -> pd.Series:
    """トレンド判定 (終値 > SMA) × ボラティリティ・ターゲット建玉。"""
    c = df["close"]
    trend = (c > sma(c, slow)).astype(float)
    vol = c.pct_change().rolling(vol_n).std() * np.sqrt(bars_per_year)
    size = (target / vol).clip(upper=1.0)
    return (trend * size).fillna(0.0)


def rsi_reversion(df: pd.DataFrame, n: int, low: float, high: float) -> pd.Series:
    """逆張り: RSI < low で買い、RSI > high で手仕舞い。"""
    r = rsi(df["close"], n)
    return _hold_state(r < low, r > high)


def bollinger_reversion(df: pd.DataFrame, n: int, k: float) -> pd.Series:
    """逆張り: 終値 < 下バンドで買い、中心線(SMA)回帰で手仕舞い。"""
    c = df["close"]
    m, sd = sma(c, n), c.rolling(n).std()
    return _hold_state(c < m - k * sd, c > m)


def range_rebalance(df: pd.DataFrame, n: int) -> pd.Series:
    """グリッド取引の近似: 過去 n 本のレンジ内で安いほどBTC比率を上げ、高いほど下げる。

    実際のグリッド（指値の網）は足内の値動きで約定するため、足ベースでは近似にとどまる。
    """
    hi = df["high"].rolling(n).max()
    lo = df["low"].rolling(n).min()
    pos = ((hi - df["close"]) / (hi - lo)).clip(0, 1)
    # 1/10 単位に量子化（= 10段グリッド相当、細かすぎる売買を抑制）
    return (pos * 10).round().div(10).fillna(0.0)


# ---------- registry ----------
@dataclass
class StrategySpec:
    name: str
    style: str  # 取引スタイル分類
    fn: Callable[..., pd.Series]
    grid: dict = field(default_factory=dict)

    def params(self) -> list[dict]:
        if not self.grid:
            return [{}]
        keys = list(self.grid)
        combos = [dict(zip(keys, v)) for v in itertools.product(*self.grid.values())]
        return [p for p in combos if _valid(self.name, p)]


def _valid(name: str, p: dict) -> bool:
    if "fast" in p and p["fast"] >= p["slow"]:
        return False
    if name == "donchian" and p["exit"] > p["entry"]:
        return False
    if name == "rsi_reversion" and p["low"] >= p["high"]:
        return False
    return True


def registry(bars_per_year: int = 365, scale: float = 1.0) -> list[StrategySpec]:
    """scale: 時間足に応じて日数ベースのパラメータを本数に換算する係数 (1day=1, 4hour=6)。"""
    def s(xs):
        return sorted({max(2, int(round(x * scale))) for x in xs})

    return [
        StrategySpec("buy_hold", "ガチホ(基準)", buy_hold),
        StrategySpec("sma_cross", "トレンドフォロー", sma_cross,
                     {"fast": s([5, 10, 20, 50]), "slow": s([30, 50, 100, 200])}),
        StrategySpec("ema_cross", "トレンドフォロー", ema_cross,
                     {"fast": s([5, 10, 20, 50]), "slow": s([30, 50, 100, 200])}),
        StrategySpec("donchian", "ブレイクアウト", donchian,
                     {"entry": s([20, 40, 55, 100]), "exit": s([10, 20, 40])}),
        StrategySpec("tsmom", "モメンタム", tsmom,
                     {"lookback": s([14, 30, 60, 90, 180])}),
        StrategySpec("trend_voltarget", "トレンド+リスク調整",
                     lambda df, slow, vol_n, target: trend_voltarget(
                         df, slow, vol_n, target, bars_per_year),
                     {"slow": s([50, 100, 200]), "vol_n": s([20, 60]),
                      "target": [0.3, 0.5, 0.8]}),
        StrategySpec("rsi_reversion", "逆張り", rsi_reversion,
                     {"n": [7, 14], "low": [20, 25, 30, 35], "high": [50, 60, 70]}),
        StrategySpec("bollinger_reversion", "逆張り", bollinger_reversion,
                     {"n": s([10, 20, 40]), "k": [1.5, 2.0, 2.5]}),
        StrategySpec("range_rebalance", "グリッド(近似)", range_rebalance,
                     {"n": s([10, 20, 40, 60, 100])}),
    ]
