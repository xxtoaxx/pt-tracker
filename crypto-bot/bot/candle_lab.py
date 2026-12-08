"""ローソク足ルールの総当たり検証（株・ETF・金、日足/週足/月足）。

Part A: 条件付き統計（売買ルールではなく「次の足」の傾向）
  - 陽線/陰線の次の足の上昇確率・平均リターン、連続陽線/陰線の後
  - 次の足が前足高値を超える確率 / 前足安値を割る確率
Part B: 売買システム（コスト込み、逆指値は前足の高安値で約定、窓開けは始値で約定）
  BH               : ガチホ
  phb_1bar         : 前足高値ブレイクで買い → その足の終値で手仕舞い
  plb_1bar_short   : 前足安値割れで売り(空売り) → その足の終値で買い戻し
  phb_trail        : 前足高値ブレイクで買い → 前足安値割れで手仕舞い（毎足ストップ更新）
  phb_trail3       : 同上、手仕舞いは直近3本安値割れ
  plb_trail_short  : 前足安値割れで空売り → 前足高値ブレイクで買い戻し
  sar              : 前足高値ブレイクで買い⇔前足安値割れで売り（ドテン）
  bull_next        : 陽線の次の足を始値買い→終値手仕舞い
  bear_next        : 陰線の次の足を始値買い→終値手仕舞い（押し目買い）
  bull_hold        : 陽線確定で次足始値買い、陰線確定で次足始値売り
  sma_only         : 終値 > SMA で保有、下回ったら次足始値で手仕舞い（比較用の古典的フィルタ）
  各システムに trend フィルタ（判断時点の終値 > SMA、空売りは < SMA）版あり。
  SMA: 日足200 / 週足40 / 月足10（ほぼ同じ約10ヶ月）。

同一足で建玉と損切りの両方に届いた場合は損切りが先（不利側）とみなす。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stocks_data as sd

ANN = {"D": 252, "W": 52, "M": 12, "Y": 1}
SMA_N = {"D": 200, "W": 40, "M": 10, "Y": 1}
REPORT = Path(__file__).resolve().parent.parent / "reports" / "candle_lab"


# ======================= Part A: conditional stats =======================
def cond_stats(df: pd.DataFrame) -> dict:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    ret = c.pct_change()
    nxt = ret.shift(-1)
    bull = c > o
    bear = c < o
    s = {}
    s["n"] = int(nxt.notna().sum())
    s["p_up"] = float((nxt > 0).mean())
    s["mean"] = float(nxt.mean())
    for name, m in {"bull": bull, "bear": bear,
                    "bull2": bull & bull.shift(1, fill_value=False),
                    "bear2": bear & bear.shift(1, fill_value=False),
                    "bull3": bull & bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False),
                    "bear3": bear & bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False)
                    }.items():
        x = nxt[m].dropna()
        s[f"p_up|{name}"] = float((x > 0).mean()) if len(x) else np.nan
        s[f"mean|{name}"] = float(x.mean()) if len(x) else np.nan
        s[f"n|{name}"] = int(len(x))
    s["p_break_high"] = float((h.shift(-1) > h).mean())
    s["p_break_low"] = float((l.shift(-1) < l).mean())
    # 前足高値を抜けた足の「抜けた価格→終値」リターン
    bh = h.shift(-1) > h
    entry = np.maximum(o.shift(-1), h)
    s["ret_after_break_high"] = float((c.shift(-1)[bh] / entry[bh] - 1).mean())
    bl = l.shift(-1) < l
    entry_s = np.minimum(o.shift(-1), l)
    s["ret_after_break_low"] = float((c.shift(-1)[bl] / entry_s[bl] - 1).mean())
    return s


# ======================= Part B: systems =======================
def simulate(df: pd.DataFrame, system: str, tf: str, trend: bool, cost: float,
             worst_case: bool = True):
    """戻り値: (各足リターン ndarray, 建玉フラグ ndarray, トレード損益率 list)"""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(c)
    sma = df["close"].rolling(SMA_N[tf]).mean().to_numpy()
    up_ok = c > sma        # 足 t 確定時点で分かる
    dn_ok = c < sma
    r = np.zeros(n)
    held = np.zeros(n)
    trades = []
    pos = 0          # +1 / -1 / 0
    entry_px = 0.0
    if system == "BH":
        r[1:] = c[1:] / c[:-1] - 1
        r[1] -= cost
        held[1:] = 1
        return r, held, [c[-1] / c[0] - 1]

    def allow_long(t):   # 足 t の判断に使うのは t-1 確定までの情報
        return (not trend) or bool(up_ok[t - 1])

    def allow_short(t):
        return (not trend) or bool(dn_ok[t - 1])

    for t in range(1, n):
        pc = c[t - 1]
        # ---------- one-bar systems (足の中で完結) ----------
        if system in ("phb_1bar", "plb_1bar_short", "bull_next", "bear_next"):
            px = None
            if system == "phb_1bar" and h[t] > h[t - 1] and allow_long(t):
                px, d = max(o[t], h[t - 1]), 1
            elif system == "plb_1bar_short" and l[t] < l[t - 1] and allow_short(t):
                px, d = min(o[t], l[t - 1]), -1
            elif system == "bull_next" and c[t - 1] > o[t - 1] and allow_long(t):
                px, d = o[t], 1
            elif system == "bear_next" and c[t - 1] < o[t - 1] and allow_long(t):
                px, d = o[t], 1
            if px is not None:
                g = d * (c[t] / px - 1) - 2 * cost
                r[t] = g
                held[t] = 1
                trades.append(g)
            continue

        # ---------- position systems ----------
        bar_ret = 0.0
        if pos != 0:
            held[t] = 1
            # exit / reverse checks (不利側優先)
            if system in ("phb_trail", "phb_trail3", "sar") and pos == 1:
                lv = l[t - 1] if system != "phb_trail3" else l[max(0, t - 3):t].min()
                if l[t] <= lv:
                    x = min(o[t], lv)
                    bar_ret = x / pc - 1 - cost
                    trades.append(x / entry_px - 1 - 2 * cost)
                    pos = 0
                    if system == "sar":
                        pos, entry_px = -1, x
                        bar_ret += -(c[t] / x - 1) - cost
                    r[t] = bar_ret
                    continue
            if system in ("plb_trail_short", "sar") and pos == -1:
                lv = h[t - 1]
                if h[t] >= lv:
                    x = max(o[t], lv)
                    bar_ret = -(x / pc - 1) - cost
                    trades.append(-(x / entry_px - 1) - 2 * cost)
                    pos = 0
                    if system == "sar":
                        pos, entry_px = 1, x
                        bar_ret += (c[t] / x - 1) - cost
                    r[t] = bar_ret
                    continue
            if system == "bull_hold" and pos == 1 and c[t - 1] < o[t - 1]:
                x = o[t]
                r[t] = x / pc - 1 - cost
                trades.append(x / entry_px - 1 - 2 * cost)
                pos = 0
                continue
            if system == "sma_only" and pos == 1 and not up_ok[t - 1]:
                x = o[t]
                r[t] = x / pc - 1 - cost
                trades.append(x / entry_px - 1 - 2 * cost)
                pos = 0
                continue
            r[t] = pos * (c[t] / pc - 1)
            continue

        # flat: entry checks
        if system in ("phb_trail", "phb_trail3", "sar") and h[t] > h[t - 1] and allow_long(t):
            x = max(o[t], h[t - 1])
            # 建てた足で損切り水準にも届いたら即損切り（不利側）
            lv = l[t - 1] if system != "phb_trail3" else l[max(0, t - 3):t].min()
            held[t] = 1
            if worst_case and l[t] <= lv and system != "sar":
                g = lv / x - 1 - 2 * cost if lv < x else -2 * cost
                r[t] = g
                trades.append(g)
                continue
            pos, entry_px = 1, x
            r[t] = c[t] / x - 1 - cost
        elif system in ("plb_trail_short", "sar") and l[t] < l[t - 1] and allow_short(t):
            x = min(o[t], l[t - 1])
            held[t] = 1
            if worst_case and h[t] >= h[t - 1] and system != "sar":
                g = -(h[t - 1] / x - 1) - 2 * cost
                r[t] = g
                trades.append(g)
                continue
            pos, entry_px = -1, x
            r[t] = -(c[t] / x - 1) - cost
        elif system == "bull_hold" and c[t - 1] > o[t - 1] and allow_long(t):
            pos, entry_px = 1, o[t]
            held[t] = 1
            r[t] = c[t] / o[t] - 1 - cost
        elif system == "sma_only" and up_ok[t - 1]:
            pos, entry_px = 1, o[t]
            held[t] = 1
            r[t] = c[t] / o[t] - 1 - cost
    if pos != 0:
        trades.append(pos * (c[-1] / entry_px - 1) - cost)
    return r, held, trades


def metrics(r: np.ndarray, held: np.ndarray, trades: list, ann: int) -> dict:
    r = r[1:]
    eq = np.cumprod(1 + r)
    years = len(r) / ann
    cagr = eq[-1] ** (1 / years) - 1 if eq[-1] > 0 else -1.0
    sd = r.std(ddof=1)
    sharpe = r.mean() / sd * np.sqrt(ann) if sd > 0 else 0.0
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    tr = np.array(trades) if trades else np.array([np.nan])
    wins, losses = tr[tr > 0], tr[tr <= 0]
    return {
        "cagr": float(cagr), "sharpe": float(sharpe), "maxdd": mdd,
        "exposure": float(held[1:].mean()), "trades": int(len(trades)),
        "win_rate": float((tr > 0).mean()) if trades else np.nan,
        "avg_win": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "pf": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "trade_mean": float(np.nanmean(tr)),
        "trade_t": float(np.nanmean(tr) / np.nanstd(tr, ddof=1) * np.sqrt(len(tr)))
        if len(tr) > 2 else np.nan,
        "years": years,
        "trades_per_yr": len(trades) / years if years else np.nan,
    }


SYSTEMS = ["BH", "phb_1bar", "plb_1bar_short", "phb_trail", "phb_trail3", "plb_trail_short",
           "sar", "bull_next", "bear_next", "bull_hold", "sma_only"]


def run_all(data: dict, cost: float, min_bars: dict | None = None) -> pd.DataFrame:
    min_bars = min_bars or {"D": 500, "W": 150, "M": 36}
    rows = []
    for sym, d0 in data.items():
        for tf in ("D", "W", "M"):
            df = sd.resample(d0, tf)
            if len(df) < min_bars[tf]:
                continue
            half = len(df) // 2
            for system in SYSTEMS:
                for trend in (False, True):
                    if system in ("BH", "sma_only") and trend:
                        continue
                    r, held, tr = simulate(df, system, tf, trend, cost)
                    m = metrics(r, held, tr, ANN[tf])
                    # 前半/後半
                    m1 = metrics(r[:half], held[:half], [0, 0, 0], ANN[tf])
                    m2 = metrics(np.r_[0, r[half:]], np.r_[0, held[half:]], [0, 0, 0], ANN[tf])
                    rows.append({"symbol": sym, "group": sd.group_of(sym), "tf": tf,
                                 "system": system, "trend": trend, **m,
                                 "sharpe_h1": m1["sharpe"], "sharpe_h2": m2["sharpe"],
                                 "cagr_h1": m1["cagr"], "cagr_h2": m2["cagr"]})
    res = pd.DataFrame(rows)
    bh = res[res.system == "BH"].set_index(["symbol", "tf"])
    for k in ("sharpe", "cagr", "maxdd", "sharpe_h1", "sharpe_h2"):
        res[f"bh_{k}"] = [bh.loc[(s, t), k] for s, t in zip(res.symbol, res.tf)]
    res["d_sharpe"] = res.sharpe - res.bh_sharpe
    res["d_cagr"] = res.cagr - res.bh_cagr
    res["beat_h1"] = res.sharpe_h1 > res.bh_sharpe_h1
    res["beat_h2"] = res.sharpe_h2 > res.bh_sharpe_h2
    return res


def aggregate(res: pd.DataFrame) -> pd.DataFrame:
    g = res[res.system != "BH"].groupby(["group", "tf", "system", "trend"])
    out = g.agg(n=("symbol", "count"),
                med_cagr=("cagr", "median"), med_d_cagr=("d_cagr", "median"),
                med_sharpe=("sharpe", "median"), med_d_sharpe=("d_sharpe", "median"),
                share_beat=("d_sharpe", lambda x: float((x > 0).mean())),
                share_beat_both_halves=("beat_h1", "mean"),
                med_maxdd=("maxdd", "median"), med_bh_maxdd=("bh_maxdd", "median"),
                med_exposure=("exposure", "median"), med_trades_per_yr=("trades_per_yr", "median"),
                med_win=("win_rate", "median"), med_trade_t=("trade_t", "median"))
    both = res[res.system != "BH"].assign(bb=lambda x: x.beat_h1 & x.beat_h2) \
        .groupby(["group", "tf", "system", "trend"])["bb"].mean()
    out["share_beat_both_halves"] = both
    return out.reset_index()


def cond_table(data: dict) -> pd.DataFrame:
    rows = []
    for sym, d0 in data.items():
        for tf in ("D", "W", "M"):
            df = sd.resample(d0, tf)
            if len(df) < 36:
                continue
            rows.append({"symbol": sym, "group": sd.group_of(sym), "tf": tf, **cond_stats(df)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cost", type=float, default=0.0007, help="片道コスト（手数料+スリッページ）")
    a = ap.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    data = sd.load_all()
    ct = cond_table(data)
    ct.to_csv(REPORT / "cond_stats.csv", index=False)
    res = run_all(data, a.cost)
    res.to_csv(REPORT / f"systems_cost{a.cost}.csv", index=False)
    agg = aggregate(res)
    agg.to_csv(REPORT / f"aggregate_cost{a.cost}.csv", index=False)
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()


# ======================= 精密版: 週足/月足の水準を日足でなぞる =======================
def simulate_precise(daily: pd.DataFrame, tf: str, system: str, trend: bool, cost: float,
                     worst_case: bool = True):
    """週足/月足の前足高安値を使うシステムを、日足の値動きで約定判定する。

    system: phb_trail / phb_1bar / plb_trail_short
    曖昧さは「同じ日の中」だけに縮小（worst_case で不利/有利側を選ぶ）。
    戻り値: 日次リターン, 建玉, トレード損益率
    """
    per = sd.resample(daily, tf)
    sma = per["close"].rolling(SMA_N[tf]).mean()
    # 各日付が属する期間の終端ラベル
    pid = daily.index.to_series().dt.to_period({"W": "W-FRI", "M": "M", "Y": "Y"}[tf]).dt.end_time.dt.normalize()
    per_end = per.index.normalize()
    pos_of = {p: i for i, p in enumerate(per_end)}
    idx = np.array([pos_of.get(p, -1) for p in pid])
    o, h, l, c = (daily[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ph, pl, pc_ = (per[k].to_numpy(float) for k in ("high", "low", "close"))
    ps = sma.to_numpy()
    n = len(c)
    r, held, trades = np.zeros(n), np.zeros(n), []
    pos, entry, stop = 0, 0.0, np.nan
    last_k = -1
    for t in range(1, n):
        k = idx[t]
        if k <= 0:
            continue
        hi_lv, lo_lv = ph[k - 1], pl[k - 1]
        okL = (not trend) or pc_[k - 1] > ps[k - 1]
        okS = (not trend) or pc_[k - 1] < ps[k - 1]
        last_day_of_period = (t == n - 1) or idx[t + 1] != k
        prev = c[t - 1]
        if pos == 1:
            held[t] = 1
            stop = lo_lv if system == "phb_trail" else stop
            if system == "phb_trail" and l[t] <= stop:
                x = min(o[t], stop)
                r[t] = x / prev - 1 - cost
                trades.append(x / entry - 1 - 2 * cost)
                pos = 0
                continue
            r[t] = c[t] / prev - 1
            if system == "phb_1bar" and last_day_of_period:
                r[t] -= cost
                trades.append(c[t] / entry - 1 - 2 * cost)
                pos = 0
            continue
        if pos == -1:
            held[t] = 1
            if h[t] >= hi_lv:
                x = max(o[t], hi_lv)
                r[t] = -(x / prev - 1) - cost
                trades.append(-(x / entry - 1) - 2 * cost)
                pos = 0
                continue
            r[t] = -(c[t] / prev - 1)
            continue
        # flat
        if system in ("phb_trail", "phb_1bar") and okL and h[t] >= hi_lv:
            # phb_1bar は期間内の最初のブレイクのみ（期間ごとに1回）
            if system == "phb_1bar" and k == last_k:
                continue
            x = max(o[t], hi_lv)
            held[t] = 1
            if system == "phb_trail" and worst_case and l[t] <= lo_lv:
                g = lo_lv / x - 1 - 2 * cost
                r[t] = g
                trades.append(g)
                continue
            pos, entry = 1, x
            r[t] = c[t] / x - 1 - cost
            if system == "phb_1bar":
                last_k = k
                if last_day_of_period:
                    r[t] -= cost
                    trades.append(c[t] / x - 1 - 2 * cost)
                    pos = 0
        elif system == "plb_trail_short" and okS and l[t] <= lo_lv:
            x = min(o[t], lo_lv)
            held[t] = 1
            if worst_case and h[t] >= hi_lv:
                g = -(hi_lv / x - 1) - 2 * cost
                r[t] = g
                trades.append(g)
                continue
            pos, entry = -1, x
            r[t] = -(c[t] / x - 1) - cost
    if pos != 0:
        trades.append(pos * (c[-1] / entry - 1) - cost)
    return r, held, trades
