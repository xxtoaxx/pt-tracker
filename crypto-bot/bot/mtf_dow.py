"""手法検証: マルチタイムフレーム(日足/4H/1H/15分) のダウ理論トレンド一致 → トレンドフォロー。

ルール（機械化。曖昧な点は仮定として明示）:
  * 各時間足でスイング高値/安値を検出: 前後 k 本より高い(安い)足。右側 k 本の確定後に初めて使う
    （= 先読みなし。確定までに k 本の遅れがある）
  * ダウ上昇: 直近スイング高値 > 1つ前の高値 かつ 直近スイング安値 > 1つ前の安値
               かつ 終値が直近スイング安値を割っていない
    ダウ下降: その反対
  * 上位足の状態は「確定した上位足」までの情報のみ使う（未確定の日足等は見ない）
  * エントリー: 4つの時間足の向きが「一致していない→一致した」15分足の確定時 → 次の足の始値
  * 損切り（＝ダウ崩れ）: exit_tf の直近確定スイング安値（ショートは高値）に逆指値。
    新しいスイング安値が確定すれば引き上げる（トレーリング）。利確はなし（崩れるまで保有）
  * ギャップで逆指値を越えて始まった場合は始値で約定
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data
from .ema_touch import summarize

RULE = {"15min": "15min", "1hour": "1h", "4hour": "4h", "1day": "1D"}


def resample(df15: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "15min":
        return df15
    r = df15.resample(RULE[tf], label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return r.dropna(subset=["open"])


def swings(df: pd.DataFrame, k: int) -> tuple[pd.Series, pd.Series]:
    """確定時点に値が出るスイング高値/安値（確定していない足は NaN）。"""
    h, l = df["high"], df["low"]
    win = 2 * k + 1
    is_hi = h == h.rolling(win, center=True).max()
    is_lo = l == l.rolling(win, center=True).min()
    # 足 i のスイングは i+k で確定 → k 本後ろにずらして「その時点で分かっている値」にする
    sh = h.where(is_hi).shift(k)
    sl = l.where(is_lo).shift(k)
    return sh, sl


def dow_state(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """各足の確定時点でのダウ状態 (+1/-1/0) と直近スイング高安値。"""
    sh, sl = swings(df, k)
    last_h = sh.ffill()
    last_l = sl.ffill()
    prev_h = sh.dropna().shift(1).reindex(df.index).ffill()
    prev_l = sl.dropna().shift(1).reindex(df.index).ffill()
    c = df["close"]
    up = (last_h > prev_h) & (last_l > prev_l) & (c >= last_l)
    dn = (last_h < prev_h) & (last_l < prev_l) & (c <= last_h)
    st = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=df.index)
    return pd.DataFrame({"state": st, "swing_hi": last_h, "swing_lo": last_l})


def to_base(higher: pd.DataFrame, tf: str, base_index: pd.DatetimeIndex) -> pd.DataFrame:
    """上位足の値を、その足が確定した時刻以降の15分足に割り当てる。"""
    step = pd.Timedelta(RULE[tf])
    shifted = higher.copy()
    # 15分足の index は足の開始時刻。上位足(開始 T)が確定するのは T+step。
    # 15分足 t(開始) の確定は t+15min なので、t+15min >= T+step で利用可能。
    shifted.index = higher.index + step - pd.Timedelta("15min")
    return shifted.reindex(base_index, method="ffill")


@dataclass
class Params:
    k: int = 3                 # スイング判定の左右本数
    tfs: tuple = ("1day", "4hour", "1hour", "15min")
    exit_tf: str = "1hour"     # どの時間足のダウ崩れで手仕舞うか
    side: str = "both"
    fee: float = 0.001
    slip: float = 0.0002


def build(df15: pd.DataFrame, p: Params) -> pd.DataFrame:
    cols = {}
    for tf in set(p.tfs) | {p.exit_tf}:
        st = dow_state(resample(df15, tf), p.k)
        b = to_base(st, tf, df15.index)
        cols[f"st_{tf}"] = b["state"]
        cols[f"hi_{tf}"] = b["swing_hi"]
        cols[f"lo_{tf}"] = b["swing_lo"]
    x = pd.DataFrame(cols, index=df15.index)
    states = x[[f"st_{tf}" for tf in p.tfs]]
    allup = (states == 1).all(axis=1)
    alldn = (states == -1).all(axis=1)
    x["long_sig"] = allup & ~allup.shift(1, fill_value=False)
    x["short_sig"] = alldn & ~alldn.shift(1, fill_value=False)
    return x


def backtest(df15: pd.DataFrame, p: Params) -> pd.DataFrame:
    x = build(df15, p)
    o, h, l, c = (df15[k].to_numpy() for k in ("open", "high", "low", "close"))
    ls, ss = x["long_sig"].to_numpy(), x["short_sig"].to_numpy()
    lo, hi = x[f"lo_{p.exit_tf}"].to_numpy(), x[f"hi_{p.exit_tf}"].to_numpy()
    if p.side == "long":
        ss = np.zeros_like(ss)
    if p.side == "short":
        ls = np.zeros_like(ls)
    n, i, trades = len(df15), 0, []
    while i < n - 1:
        d = 1 if ls[i] else (-1 if ss[i] else 0)
        if d == 0:
            i += 1
            continue
        j = i + 1
        entry = o[j]
        stop = lo[i] if d == 1 else hi[i]
        risk = (entry - stop) * d
        if not np.isfinite(risk) or risk <= 0:
            i += 1
            continue
        k, exit_px = j, None
        while k < n:
            if d == 1 and l[k] <= stop:
                exit_px = min(o[k], stop) if k > j else stop
                break
            if d == -1 and h[k] >= stop:
                exit_px = max(o[k], stop) if k > j else stop
                break
            # 足 k の確定後に分かったスイングで逆指値を有利な方向にだけ更新
            ns = lo[k] if d == 1 else hi[k]
            if np.isfinite(ns) and (ns - stop) * d > 0:
                stop = ns
            k += 1
        reason = "stop"
        if exit_px is None:
            exit_px, k, reason = c[-1], n - 1, "open"
        pnl = (exit_px - entry) * d
        cost = entry * (p.fee + p.slip) * 2
        trades.append({"entry_time": df15.index[j], "exit_time": df15.index[k], "side": d,
                       "entry": entry, "exit": exit_px, "risk_pct": risk / entry,
                       "r_gross": pnl / risk, "r_net": (pnl - cost) / risk,
                       "ret_net": (pnl - cost) / entry, "reason": reason,
                       "hours": (k - j + 1) / 4})
        i = k + 1
    return pd.DataFrame(trades)


def report(df15: pd.DataFrame, label: str, fee: float, slip: float) -> pd.DataFrame:
    rows = []
    for k in (2, 3, 5):
        for ex in ("15min", "1hour", "4hour"):
            t = backtest(df15, Params(k=k, exit_tf=ex, fee=fee, slip=slip))
            s = summarize(t)
            if len(t):
                r = t["r_gross"].clip(-3, 20)
                s["t_gross"] = float(r.mean() / r.std() * np.sqrt(len(r)))
                s["avg_hours"] = float(t["hours"].mean())
                s["sum_ret_net"] = float(t["ret_net"].sum())
            rows.append({"k": k, "exit_tf": ex, **s})
    out = pd.DataFrame(rows)
    print(f"\n=== {label}  {df15.index[0].date()}..{df15.index[-1].date()} "
          f"fee={fee:.3%}+slip={slip:.3%} ===")
    print(out[["k", "exit_tf", "trades", "win_rate_gross", "avg_win_R", "avg_loss_R",
               "sum_R_gross", "t_gross", "exp_R_net", "median_risk_pct", "avg_hours",
               "sum_ret_net", "ret_1pct_risk", "maxdd_1pct_risk"]].round(3).to_string(index=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", default=["btc_jpy", "eth_jpy", "xrp_jpy"])
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slip", type=float, default=0.0002)
    a = ap.parse_args()
    for pair in a.pairs:
        report(data.load(pair, "15min", start=a.start), pair, a.fee, a.slip)


if __name__ == "__main__":
    main()
