"""手法検証: EMA20 × 15分足 × EMAタッチ足のローソク足パターン。

ルール（投稿の記述を機械化。曖昧な点は仮定として明示）:
  ロング
    1. 終値が EMA を下から上に抜けて確定（close[t-1] <= ema[t-1] かつ close[t] > ema[t]）
       → ロング待機状態。終値が EMA を下抜けたら待機解除（ショート待機へ）
    2. 待機中に「EMAにタッチ」: 安値 <= EMA かつ 終値 > EMA の足（EMAの上に位置したままヒゲで触れる）
       ※抜けた足そのものはタッチ足に数えない
    3. タッチ足が指定パターン（pattern 引数）に該当
    4. 次の足の始値でエントリー
  ショート: 完全に反対
  損切り: 直近安値（エントリー時点で直近 swing 本の最安値）/ ショートは直近高値
  利確  : 直近高値（同じく直近 swing 本の最高値）/ ショートは直近安値
          利確幅がない（エントリー価格が既に直近高値以上）場合は見送り
  同一足で損切りと利確の両方に届いた場合は損切りが先とみなす（保守的）
  ポジションは同時に1つまで

[仮定] 投稿画像の「4つのローソク足パターン」は未確認。一般的な押し目買いの4形
  (ピンバー / 包み足 / はらみ足 / 十字線) と推測して実装。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data
from .strategies import ema


# ---------------- candle patterns (long 向き。short は価格を反転して判定) ----------------
def _parts(o, h, l, c):
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    return rng, body, upper, lower


def pinbar(o, h, l, c, po, pc):
    rng, body, upper, lower = _parts(o, h, l, c)
    return (lower >= 2 * body) & (lower >= 0.5 * rng) & (upper <= 0.25 * rng)


def engulfing(o, h, l, c, po, pc):
    return (c > o) & (pc < po) & (c >= po) & (o <= pc)


def inside(o, h, l, c, po, pc):
    # はらみ足（陽線）: 前足（陰線）の実体内に収まる陽線
    return (c > o) & (pc < po) & (c <= po) & (o >= pc)


def doji(o, h, l, c, po, pc):
    rng, body, upper, lower = _parts(o, h, l, c)
    return body <= 0.1 * rng


PATTERNS = {
    "none": lambda *a: pd.Series(True, index=a[0].index),
    "pinbar": pinbar,
    "engulfing": engulfing,
    "inside": inside,
    "doji": doji,
}


def pattern_mask(df: pd.DataFrame, name: str, side: str) -> pd.Series:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    if side == "short":  # 価格反転でショート用の形を判定
        o, h, l, c = -o, -l, -h, -c
    po, pc = o.shift(1), c.shift(1)
    names = ["pinbar", "engulfing", "inside", "doji"] if name == "any4" else name.split("+")
    m = pd.Series(False, index=df.index)
    for n in names:
        m |= PATTERNS[n](o, h, l, c, po, pc).fillna(False)
    return m


# ---------------- signals ----------------
def signals(df: pd.DataFrame, n_ema: int, pattern: str) -> tuple[np.ndarray, np.ndarray]:
    c = df["close"]
    e = ema(c, n_ema)
    cross_up = (c.shift(1) <= e.shift(1)) & (c > e)
    cross_dn = (c.shift(1) >= e.shift(1)) & (c < e)
    # 待機状態: +1 = ロング待機, -1 = ショート待機（直近のクロス方向）
    st = pd.Series(np.where(cross_up, 1, np.where(cross_dn, -1, np.nan)), index=df.index).ffill()
    touch_l = (st == 1) & ~cross_up & (df["low"] <= e) & (c > e)
    touch_s = (st == -1) & ~cross_dn & (df["high"] >= e) & (c < e)
    long_sig = touch_l & pattern_mask(df, pattern, "long")
    short_sig = touch_s & pattern_mask(df, pattern, "short")
    return long_sig.to_numpy(), short_sig.to_numpy()


@dataclass
class Params:
    n_ema: int = 20
    pattern: str = "any4"      # none / pinbar / engulfing / inside / doji / any4 / a+b
    swing: int = 10            # 直近高安値の参照本数
    exit: str = "swing"        # swing / split3 / rr1 / rr1.5 / rr2 ...
    side: str = "both"         # both / long / short
    fee: float = 0.001         # 片道（bitbank BTC/JPY テイカー 0.10%）
    slip: float = 0.0002       # 片道スリッページ（仮定）


def backtest(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    hh = df["high"].rolling(p.swing).max().to_numpy()
    ll = df["low"].rolling(p.swing).min().to_numpy()
    ls, ss = signals(df, p.n_ema, p.pattern)
    if p.side == "long":
        ss[:] = False
    if p.side == "short":
        ls[:] = False
    trades = []
    i, n = 0, len(df)
    while i < n - 1:
        d = 1 if ls[i] else (-1 if ss[i] else 0)
        if d == 0 or np.isnan(hh[i]):
            i += 1
            continue
        j = i + 1
        entry = o[j]
        sl = ll[i] if d == 1 else hh[i]
        swing_tp = hh[i] if d == 1 else ll[i]
        risk = (entry - sl) * d
        if risk <= 0:
            i += 1
            continue
        if p.exit.startswith("rr"):
            targets = [entry + d * float(p.exit[2:]) * risk]
        else:
            if (swing_tp - entry) * d <= 0:  # 利確余地なし
                i += 1
                continue
            if p.exit == "split3":
                targets = [entry + (swing_tp - entry) * f for f in (1 / 3, 2 / 3, 1.0)]
            else:
                targets = [swing_tp]
        w = 1.0 / len(targets)
        remain, pnl, k = 1.0, 0.0, j
        exit_reason = "open"
        while k < n and remain > 1e-9:
            lo, hi = l[k], h[k]
            stop_hit = lo <= sl if d == 1 else hi >= sl
            if stop_hit:  # 同一足は損切り優先
                px = (min(o[k], sl) if d == 1 else max(o[k], sl)) if k > j else sl
                pnl += remain * (px - entry) * d
                remain, exit_reason = 0.0, "stop"
                break
            for tp in list(targets):
                if (hi >= tp) if d == 1 else (lo <= tp):
                    pnl += w * (tp - entry) * d
                    remain -= w
                    targets.remove(tp)
                    exit_reason = "target"
            k += 1
        if remain > 1e-9:  # データ末尾で未決済 → 終値で評価
            pnl += remain * (c[-1] - entry) * d
            k = n - 1
        cost = entry * (p.fee + p.slip) * 2
        trades.append({
            "entry_time": df.index[j], "exit_time": df.index[min(k, n - 1)], "side": d,
            "entry": entry, "sl": sl, "risk_pct": risk / entry,
            "r_gross": pnl / risk, "r_net": (pnl - cost) / risk,
            "ret_net": (pnl - cost) / entry, "reason": exit_reason,
            "bars": min(k, n - 1) - j + 1,
        })
        i = min(k, n - 1) + 1  # 決済後に次のシグナルを探す
    return pd.DataFrame(trades)


def summarize(t: pd.DataFrame, risk_per_trade: float = 0.01) -> dict:
    if t.empty:
        return {"trades": 0}
    rg, rn = t["r_gross"], t["r_net"]
    wins = rn[rn > 0]
    losses = rn[rn <= 0]
    eq = np.cumprod(1 + risk_per_trade * rn.clip(lower=-5).to_numpy())
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    avg_w, avg_l = wins.mean() if len(wins) else 0, losses.mean() if len(losses) else 0
    return {
        "trades": len(t),
        "win_rate_gross": float((rg > 0).mean()),
        "win_rate_net": float((rn > 0).mean()),
        "avg_win_R": float(avg_w),
        "avg_loss_R": float(avg_l),
        "breakeven_wr": float(-avg_l / (avg_w - avg_l)) if avg_w - avg_l else np.nan,
        "sum_R_gross": float(rg.sum()),
        "sum_R_net": float(rn.sum()),
        "exp_R_net": float(rn.mean()),
        "median_risk_pct": float(t["risk_pct"].median()),
        "cost_R_median": float((rg - rn).median()),
        "ret_1pct_risk": float(eq[-1] - 1),
        "maxdd_1pct_risk": float(dd),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", default=["btc_jpy", "eth_jpy", "xrp_jpy"])
    ap.add_argument("--timeframe", default="15min")
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slip", type=float, default=0.0002)
    a = ap.parse_args()
    for pair in a.pairs:
        df = data.load(pair, a.timeframe, start=a.start)
        rows = []
        for pat in ["none", "pinbar", "engulfing", "inside", "doji", "any4"]:
            for ex in ["swing", "split3", "rr1", "rr2"]:
                t = backtest(df, Params(pattern=pat, exit=ex, fee=a.fee, slip=a.slip))
                rows.append({"pattern": pat, "exit": ex, **summarize(t)})
        r = pd.DataFrame(rows)
        print(f"\n=== {pair} {a.timeframe} {df.index[0].date()}..{df.index[-1].date()} "
              f"({len(df)} bars) fee={a.fee:.2%}+slip={a.slip:.2%} ===")
        print(r[["pattern", "exit", "trades", "win_rate_gross", "win_rate_net", "avg_win_R",
                 "avg_loss_R", "sum_R_gross", "sum_R_net", "exp_R_net", "median_risk_pct",
                 "ret_1pct_risk"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
