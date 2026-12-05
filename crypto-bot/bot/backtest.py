"""ベクトル化バックテスト。

前提（すべて明示）:
  * pos[t] は足 t 確定時点で決め、足 t の終値で約定したとみなす。
    よってリターン r[t+1] = close[t+1]/close[t]-1 に pos[t] が乗る（先読みなし）。
    24時間市場なので「確定直後の成行 ≒ 次足始値」。
  * コスト = |Δpos| × (取引手数料 + スリッページ)。デフォルトは bitbank BTC/JPY
    テイカー 0.10% [一次情報: bitbank 2026-02-02 改定告知] + スリッページ 0.05%（仮定）。
  * 資金の分割・最小発注単位・税金は考慮しない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_FEE = 0.0010
DEFAULT_SLIPPAGE = 0.0005


@dataclass
class Result:
    returns: pd.Series   # 各足の戦略リターン（コスト控除後）
    position: pd.Series  # 各足で保有していたポジション
    turnover: pd.Series  # 各足の |Δpos|
    fees: float          # 累計コスト（初期資産比）

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()


def run(df: pd.DataFrame, pos: pd.Series, fee: float = DEFAULT_FEE,
        slippage: float = DEFAULT_SLIPPAGE) -> Result:
    pos = pos.reindex(df.index).fillna(0.0).clip(0, 1)
    ret = df["close"].pct_change().fillna(0.0)
    held = pos.shift(1).fillna(0.0)          # 足 t に保有しているのは t-1 で決めた pos
    turnover = pos.diff().abs().fillna(pos.iloc[0])
    cost = turnover * (fee + slippage)
    strat = held * ret - cost
    return Result(strat, held, turnover, float(cost.sum()))


def run_dca(df: pd.DataFrame, every: int, fee: float = DEFAULT_FEE,
            slippage: float = DEFAULT_SLIPPAGE) -> Result:
    """積立 (DCA): 期間全体で資金を N 等分し、every 本ごとに 1 単位ずつ買う。売らない。

    比較のため、未投資の JPY も分母に含めた「総資産」ベースのリターンを返す。
    """
    close = df["close"].to_numpy()
    n = len(close)
    buys = np.arange(0, n, every)
    unit = 1.0 / len(buys)
    c = fee + slippage
    cash, coin = 1.0, 0.0
    equity = np.empty(n)
    held = np.empty(n)
    turnover = np.zeros(n)
    buyset = set(buys.tolist())
    fees = 0.0
    for i in range(n):
        if i in buyset:
            spend = min(unit, cash)
            coin += spend * (1 - c) / close[i]
            cash -= spend
            fees += spend * c
            turnover[i] = spend
        equity[i] = cash + coin * close[i]
        held[i] = coin * close[i] / equity[i]
    eq = pd.Series(equity, index=df.index)
    rets = eq.pct_change().fillna(eq.iloc[0] - 1.0)
    return Result(rets, pd.Series(held, index=df.index).shift(1).fillna(0),
                  pd.Series(turnover, index=df.index), fees)


def trades(res: Result) -> list[float]:
    """ポジション保有の連続区間を1トレードとし、各トレードの損益率（コスト込み）を返す。

    建玉足（保有0だがコスト発生）も含める。部分建玉（0<pos<1）は区間として扱う。
    """
    out, cur, open_ = [], 1.0, False
    for p, t, r in zip(res.position.to_numpy(), res.turnover.to_numpy(),
                       res.returns.to_numpy()):
        if p > 0 or t > 0:
            cur *= 1 + r
            open_ = True
        elif open_:
            out.append(cur - 1)
            cur, open_ = 1.0, False
    if open_:
        out.append(cur - 1)
    return out


def metrics(res: Result, bars_per_year: int) -> dict:
    r = res.returns
    eq = res.equity
    n = len(r)
    years = n / bars_per_year
    total = eq.iloc[-1] - 1
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 and eq.iloc[-1] > 0 else np.nan
    sd = r.std()
    sharpe = r.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else 0.0
    dn = r[r < 0].std()
    sortino = r.mean() / dn * np.sqrt(bars_per_year) if dn and dn > 0 else 0.0
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    tr = trades(res)
    wins = [t for t in tr if t > 0]
    losses = [t for t in tr if t <= 0]
    pf = (sum(wins) / -sum(losses)) if losses and sum(losses) < 0 else np.inf
    return {
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": mdd,
        "calmar": cagr / -mdd if mdd < 0 else np.nan,
        "trades": len(tr),
        "win_rate": len(wins) / len(tr) if tr else np.nan,
        "profit_factor": pf,
        "exposure": float((res.position > 0).mean()),
        "turnover_per_year": float(res.turnover.sum() / years) if years else np.nan,
        "cost_total": res.fees,
    }
