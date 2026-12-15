"""5分足の前足ドテン × フィルター（事前登録）。米国株 9:30〜16:00（東部時間）、日計り（引けで手仕舞い）。

基本ルール（ユーザーの手法）:
  前足高値を上抜け → 買い（売りを持っていれば買い戻し）
  前足安値を割る   → 売り（買いを持っていれば手仕舞い）
  約定は前足の高値・安値ちょうど（窓を開けて飛び越えた場合は始値）。同じ足で両方 → 不利な順番。

フィルター（結果を見る前に決めた7通り）:
  V0 終日      : 9:35〜16:00 ずっと
  V1 寄り1時間  : 9:35〜10:30 だけ（10:30 で手仕舞い）  ← 日本株の「10:30まで」に相当
  V2 10:30以降  : 10:30〜16:00 だけ（V1 の残り。利益がどこで出ているかの確認）
  V3 寄り後レンジ抜け: 10:00 以降、9:30〜10:00 の高値より上では買いだけ、安値より下では売りだけ、間は様子見
  V4 方向性あり  : 直近12本（1時間）の効率比 ≥ 0.3 のときだけ（効率比 = 1時間の値動き ÷ 5分ごとの動きの合計。1に近いほど一方向）
  V5 出来高急増日: 9:30〜10:00 の出来高が過去20日平均の1.5倍以上の日だけ、終日
  V6 V1＋V5    : 出来高急増日の 9:35〜10:30 だけ
コスト: 1回の約定あたり 0.02%（流動性の高い米国株の売買差）と 0.05%。比較の基準は「何もしない＝0」。
期間: 2023〜2025年（2026年は使わない）。

python -m lab.intraday_filters SPY QQQ NVDA
"""
from __future__ import annotations

import sys
from datetime import time

import numpy as np
import pandas as pd

from .intraday_data import fetch

T = lambda s: time(*map(int, s.split(":")))


def day_pnl(o, h, l, c, active, long_ok, short_ok, cost, mode="path") -> tuple[float, int]:
    eq, pos, px, fills = 1.0, 0, o[0], 0
    for i in range(1, len(o)):
        eq *= 1 + pos * (o[i] / px - 1)
        px = o[i]
        if not active[i]:
            if pos != 0:
                eq *= 1 - cost
                fills += 1
                pos = 0
            px = c[i]
            continue
        ph, pl = h[i - 1], l[i - 1]
        up, dn = h[i] > ph, l[i] < pl
        if up and dn:
            if mode == "worst":
                evs = ["dn", "up"] if pos >= 0 else ["up", "dn"]
            elif mode == "best":
                evs = ["up", "dn"] if pos >= 0 else ["dn", "up"]
            else:  # 足の形: 陽線は 始値→安値→高値→終値、陰線は 始値→高値→安値→終値
                evs = ["dn", "up"] if c[i] >= o[i] else ["up", "dn"]
        else:
            evs = ["up"] if up else (["dn"] if dn else [])
        for k, ev in enumerate(evs):
            if ev == "up":
                fill = o[i] if (k == 0 and o[i] > ph) else ph
                new = 1 if long_ok[i] else 0
            else:
                fill = o[i] if (k == 0 and o[i] < pl) else pl
                new = -1 if short_ok[i] else 0
            if new != pos:
                eq *= 1 + pos * (fill / px - 1)
                eq *= 1 - cost * abs(new - pos)
                fills += abs(new - pos)
                pos, px = new, fill
            else:
                eq *= 1 + pos * (fill / px - 1)
                px = fill
        # 許可が外れた方向の建玉は手仕舞い（終値）
        if (pos == 1 and not long_ok[i]) or (pos == -1 and not short_ok[i]):
            eq *= 1 + pos * (c[i] / px - 1)
            eq *= 1 - cost
            fills += 1
            pos, px = 0, c[i]
            continue
        eq *= 1 + pos * (c[i] / px - 1)
        px = c[i]
    if pos != 0:
        eq *= 1 - cost
        fills += 1
    return eq - 1, fills


def run(sym: str, cost: float, mode: str = "path") -> pd.DataFrame:
    d = fetch(sym)
    d["day"] = d.index.normalize()
    days = list(d.groupby("day"))
    # 寄り30分の出来高（過去20日平均と比較、当日は含めない）
    ov = pd.Series({k: g.loc[g.index.time < T("10:00"), "volume"].sum() for k, g in days})
    rel = ov / ov.shift(1).rolling(20, min_periods=10).mean()
    rows = []
    for k, g in days:
        if len(g) < 60:          # 短縮取引日などは除外
            continue
        o, h, l, c = (g[x].to_numpy() for x in ("open", "high", "low", "close"))
        tm = np.array(g.index.time)
        n = len(g)
        ones = np.ones(n, bool)
        early = (tm >= T("09:35")) & (tm < T("10:30"))
        late = tm >= T("10:30")
        orng = tm < T("10:00")
        orh, orl = h[orng].max(), l[orng].min()
        prev_c = np.r_[c[0], c[:-1]]
        after10 = tm >= T("10:00")
        v3_long = after10 & (prev_c > orh)
        v3_short = after10 & (prev_c < orl)
        mv = np.abs(np.diff(np.r_[c[0], c]))
        er = np.zeros(n)
        for i in range(12, n):
            er[i - 0] = abs(c[i - 1] - c[i - 13]) / max(mv[i - 12:i].sum(), 1e-12) if i >= 13 else 0
        trend = er >= 0.3
        hv = bool(rel.get(k, np.nan) >= 1.5)
        variants = {
            "V0 終日": (ones, ones, ones),
            "V1 寄り1時間(〜10:30)": (early, ones, ones),
            "V2 10:30以降": (late, ones, ones),
            "V3 寄り後レンジ抜け": (after10, v3_long, v3_short),
            "V4 方向性あり(効率比)": (trend, ones, ones),
            "V5 出来高急増日": (ones & hv, ones, ones),
            "V6 出来高急増日×〜10:30": (early & hv, ones, ones),
        }
        for name, (act, lo, so) in variants.items():
            p, f = day_pnl(o, h, l, c, act, lo, so, cost, mode)
            rows.append({"sym": sym, "day": k, "v": name, "pnl": p, "fills": f, "active": act.any()})
    return pd.DataFrame(rows)


def summarize(t: pd.DataFrame) -> pd.DataFrame:
    def f(g):
        x = g["pnl"]
        act = g.loc[g["active"], "pnl"]
        return pd.Series({
            "1日平均(bp)": x.mean() * 1e4,
            "t値": x.mean() / x.std() * np.sqrt(len(x)) if x.std() > 0 else 0,
            "年率シャープ": x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0,
            "勝ち日%": (act > 0).mean() * 100 if len(act) else np.nan,
            "取引日数": int(g["active"].sum()),
            "1日の約定": g.loc[g["active"], "fills"].mean(),
        })
    return t.groupby(["v", "sym"]).apply(f)


def main() -> None:
    syms = sys.argv[1:] or ["SPY", "QQQ", "NVDA"]
    pd.set_option("display.width", 220)
    out = []
    for mode in ("path", "worst", "best"):
        for cost in (0.0, 0.0002):
            t = pd.concat([run(s, cost, mode) for s in syms])
            pooled = t.groupby(["v", "day"])["pnl"].mean().groupby("v")
            for v, x in pooled:
                out.append({"順番の仮定": mode, "コスト": cost, "v": v, "1日平均bp": x.mean() * 1e4,
                            "t値": x.mean() / x.std() * np.sqrt(len(x)),
                            "勝ち日%": (t[(t.v == v) & t.active].groupby("day")["pnl"].mean() > 0).mean() * 100})
            if mode == "path" and cost == 0.0002:
                print(summarize(t).round(2).to_string())
                t.to_csv("lab/intraday_filters_path_2bp.csv", index=False)
    r = pd.DataFrame(out).pivot_table(index="v", columns=["順番の仮定", "コスト"], values=["1日平均bp", "t値"])
    print(r.round(2).to_string())
    # 同じ5分足で前足の高値超えと安値割れが両方起きる割合
    d = fetch(syms[0])
    both = ((d["high"] > d["high"].shift()) & (d["low"] < d["low"].shift())).mean()
    print(f"\n{syms[0]}: 前足の高値超えと安値割れが同じ5分足で起きる割合 {both:.1%}")


if __name__ == "__main__":
    main()
