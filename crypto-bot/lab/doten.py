"""ユーザーの手法を正確に再現（逆指値・ドテン）。

ルール:
  買い  : 価格が前足の高値を上抜けた瞬間に買う（逆指値）
  買い撤退: 価格が前足の安値を割った瞬間に売る
  売り  : 価格が前足の安値を割った瞬間に空売り
  売り撤退: 価格が前足の高値を上抜けた瞬間に買い戻す
  → 前足安値割れ＝「買い撤退＋売り」、前足高値超え＝「売り撤退＋買い」なので、常にどちらかを持つドテン。
  買いだけ版: 売りをしない（安値割れで撤退して様子見、高値超えで再び買う）。

約定: 足の中の値動きを細かい足（下位データ）でなぞる。前足の高値・安値ちょうどで約定、
      窓を開けて飛び越えた場合はその細かい足の始値で約定。
      細かい足1本の中で高値超えと安値割れの両方が起きた場合は「不利な順番」と仮定（保守的）。
コスト: 片道 0.15%（ドテンは2回分）。もう一つは 0%（手数料・滑りなし）で、ルール自体の力を見る。
期間: 2025-12-31 まで（2026年は最終テスト用に残す）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bot import data as bd

END = pd.Timestamp("2025-12-31 23:59", tz="UTC")


def bars(base: pd.DataFrame, rule: str) -> pd.DataFrame:
    return base.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def simulate(base: pd.DataFrame, rule: str, cost: float, allow_short: bool, bpy: float) -> dict:
    """base（細かい足）を順に歩き、rule の足の前足高値・安値で売買する。"""
    big = bars(base, rule)
    grp = base.resample(rule, label="left", closed="left").ngroup().to_numpy()
    o, h, l, c = (base[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    bh, bl = big["high"].to_numpy(), big["low"].to_numpy()
    gid = {g: i for i, g in enumerate(sorted(set(grp)))}
    pos, eq, eqs, fills = 0, 1.0, np.empty(len(base)), 0
    last_px = o[0]
    for j in range(len(base)):
        b = gid[grp[j]]
        if b == 0:
            eqs[j] = eq
            last_px = c[j]
            continue
        ph, pl = bh[b - 1], bl[b - 1]
        # この細かい足の始値までの評価
        eq *= 1 + pos * (o[j] / last_px - 1)
        px_now = o[j]
        up, dn = h[j] > ph, l[j] < pl
        events = []
        if up and dn:                       # 両方 → 不利な順番
            events = ["dn", "up"] if pos >= 0 else ["up", "dn"]
        elif up:
            events = ["up"]
        elif dn:
            events = ["dn"]
        for k, ev in enumerate(events):
            if ev == "up":
                fill = o[j] if (k == 0 and o[j] > ph) else ph   # 窓開けで飛び越えたら始値
                new = 1
            else:
                fill = o[j] if (k == 0 and o[j] < pl) else pl
                new = -1 if allow_short else 0
            if new != pos:
                eq *= 1 + pos * (fill / px_now - 1)
                eq *= 1 - cost * abs(new - pos)
                fills += abs(new - pos)
                pos = new
            px_now = fill
        eq *= 1 + pos * (c[j] / px_now - 1)
        last_px = c[j]
        eqs[j] = eq
    e = pd.Series(eqs, index=base.index)
    d = e.resample("1D").last().dropna()
    r = d.pct_change().fillna(0)
    yrs = len(d) / 365
    return {"sharpe": r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0,
            "cagr": d.iloc[-1] ** (1 / yrs) - 1 if d.iloc[-1] > 0 else -1.0,
            "dd": (d / d.cummax() - 1).min(), "fills_yr": fills / yrs}


def bh(base: pd.DataFrame) -> dict:
    d = base["close"].astype(float).resample("1D").last().dropna()
    r = d.pct_change().fillna(0)
    yrs = len(d) / 365
    return {"sharpe": r.mean() / r.std() * np.sqrt(365), "cagr": (d.iloc[-1] / d.iloc[0]) ** (1 / yrs) - 1,
            "dd": (d / d.cummax() - 1).min(), "fills_yr": 0}


def main() -> None:
    rows = []
    plans = [("15min", "1h", "1時間足", "2025-01-01"), ("15min", "4h", "4時間足", "2025-01-01"),
             ("4hour", "1D", "日足", "2017-06-01"), ("4hour", "W-SUN", "週足", "2017-06-01"),
             ("4hour", "MS", "月足", "2017-06-01")]
    for pair in ("btc_jpy", "eth_jpy", "xrp_jpy"):
        for base_tf, rule, label, start in plans:
            base = bd.load(pair, base_tf, start="2024-12-01" if base_tf == "15min" else "2017-06-01")[["open", "high", "low", "close"]].astype(float)
            base = base[(base.index >= pd.Timestamp(start, tz="UTC")) & (base.index <= END)]
            rows.append({"pair": pair[:3], "足": label, "rule": "B&H", **bh(base)})
            for cost in (0.0015, 0.0):
                for short in (True, False):
                    name = ("ドテン(売買両方)" if short else "買いだけ") + (" コスト0" if cost == 0 else "")
                    rows.append({"pair": pair[:3], "足": label, "rule": name,
                                 **simulate(base, rule, cost, short, 365)})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    order = ["B&H", "ドテン(売買両方)", "買いだけ", "ドテン(売買両方) コスト0", "買いだけ コスト0"]
    for col in ("sharpe", "cagr", "dd", "fills_yr"):
        p = t.pivot_table(index=["足", "pair"], columns="rule", values=col)[order]
        p = p.reindex(["1時間足", "4時間足", "日足", "週足", "月足"], level=0)
        print(f"\n-- {col}")
        print(p.round(2).to_string())
    t.to_csv("lab/doten_results.csv", index=False)


if __name__ == "__main__":
    main()
