"""業種モメンタム・スクリーナー（米国セクターETF 11業種）。

ルール（Moskowitz-Grinblatt 1999 の定番設定）:
  毎月末、各セクターETFの「過去12ヶ月リターン（直近1ヶ月を除く = 12-1）」を計算し、
  上位 N 業種を等金額で保有、翌月末に入れ替える。

使い方:
  python -m bot.sector_mom                 # 最新の確定月末で上位3業種を表示
  python -m bot.sector_mom --top 2
  python -m bot.sector_mom --hold XLK XLE  # 現在の保有と比べて売買指示を表示
  python -m bot.sector_mom --backtest      # ETFでの実績（1999年〜）

データ: Tiingo（配当込み調整後終値）。キャッシュは1日で更新。
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np
import pandas as pd

from . import stocks_data as sd

SECTORS = {
    "XLK": "情報技術", "XLF": "金融", "XLV": "ヘルスケア", "XLE": "エネルギー",
    "XLI": "資本財", "XLY": "一般消費財", "XLP": "生活必需品", "XLU": "公益",
    "XLB": "素材", "XLRE": "不動産", "XLC": "通信サービス",
}
BENCH = "SPY"


def load_prices(refresh_days: int = 1) -> pd.DataFrame:
    out = {}
    for sym in list(SECTORS) + [BENCH]:
        path = sd.CACHE / f"{sym}.csv"
        stale = (not path.exists() or
                 time.time() - path.stat().st_mtime > refresh_days * 86400)
        try:
            out[sym] = sd.load(sym, refresh=stale)["close"]
        except RuntimeError as e:
            if not path.exists():
                raise
            print(f"[warn] {e} → キャッシュを使用（{sym}）")
            out[sym] = sd.load(sym)["close"]
        if stale:
            time.sleep(0.3)
    return pd.DataFrame(out).sort_index()


def month_end_prices(px: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """確定した月末のみ（当月の途中経過は含めない）。"""
    pm = px.resample("ME").last()
    today = today or pd.Timestamp(dt.date.today())
    last_day = px.index[-1]
    if pm.index[-1].to_period("M") == last_day.to_period("M") and \
            last_day < pm.index[-1] - pd.Timedelta(days=3):
        pm = pm.iloc[:-1]
    return pm


def momentum(pm: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    return pm.shift(skip) / pm.shift(lookback) - 1


def ranking(px: pd.DataFrame, top: int = 3) -> tuple[pd.Timestamp, pd.DataFrame]:
    pm = month_end_prices(px)
    mom = momentum(pm)
    asof = pm.index[-1]
    m = mom.iloc[-1].drop(BENCH).dropna().sort_values(ascending=False)
    r12 = (pm.iloc[-1] / pm.iloc[-13] - 1).reindex(m.index)
    r1 = (pm.iloc[-1] / pm.iloc[-2] - 1).reindex(m.index)
    df = pd.DataFrame({
        "業種": [SECTORS[s] for s in m.index],
        "12-1ヶ月": m.values, "直近12ヶ月": r12.values, "直近1ヶ月": r1.values,
    }, index=m.index)
    df.insert(0, "順位", range(1, len(df) + 1))
    df["判定"] = ["買い" if i < top else "" for i in range(len(df))]
    spy = mom.iloc[-1][BENCH]
    df.attrs["spy_mom"] = float(spy)
    return asof, df


def backtest(px: pd.DataFrame, top: int = 3, cost: float = 0.001,
             min_assets: int = 8) -> pd.DataFrame:
    pm = month_end_prices(px)
    rets = pm.pct_change()
    mom = momentum(pm)
    sectors = [s for s in SECTORS if s in pm]
    prev = pd.Series(0.0, index=sectors)
    rows = []
    for i in range(12, len(pm) - 1):
        m = mom.iloc[i][sectors].dropna()
        if len(m) < min_assets:
            continue
        pick = m.nlargest(top).index
        w = pd.Series(0.0, index=sectors)
        w[pick] = 1 / top
        turn = (w - prev).abs().sum()
        nxt = rets.iloc[i + 1]
        r = float((w * nxt[sectors].fillna(0)).sum() - turn * cost)
        ew = float(nxt[m.index].mean())
        rows.append({"date": pm.index[i + 1], "strategy": r, "SPY": float(nxt[BENCH]),
                     "sector_ew": ew, "picks": ",".join(pick), "turnover": turn})
        drift = w * (1 + nxt[sectors].fillna(0))
        prev = drift / drift.sum()
    return pd.DataFrame(rows).set_index("date")


def _stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"年率": eq.iloc[-1] ** (1 / yrs) - 1, "最大DD": (eq / eq.cummax() - 1).min(),
            "シャープ(rf=0)": r.mean() / r.std() * np.sqrt(12), "年数": yrs}


def print_backtest(bt: pd.DataFrame) -> None:
    print(f"\n=== 実績検証（ETF版、{bt.index[0]:%Y-%m}〜{bt.index[-1]:%Y-%m}、片道コスト0.1%） ===")
    for a, b in [(None, None), ("2010", None), ("2020", None)]:
        x = bt[a:b] if a else bt
        tab = pd.DataFrame({k: _stats(x[k]) for k in ("strategy", "SPY", "sector_ew")}).T
        tab.index = ["業種モメンタム", "SPY(ガチホ)", "11業種 等金額"]
        print(f"\n-- {x.index[0]:%Y}〜 --")
        print(tab.to_string(float_format=lambda v: f"{v:.2f}" if abs(v) > 1.5 else f"{v:.1%}"))
    print(f"\n片道回転率: 年 {bt.turnover.mean() * 12 / 2:.1f} 回分")
    yr = bt[["strategy", "SPY"]].groupby(bt.index.year).apply(lambda x: (1 + x).prod() - 1)
    yr["差"] = yr.strategy - yr.SPY
    print("\n年別リターン:")
    print((yr * 100).round(1).rename(columns={"strategy": "業種モメンタム"}).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--hold", nargs="*", default=None, help="現在保有しているETF")
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args()

    px = load_prices()
    asof, df = ranking(px, a.top)
    nxt = (asof + pd.offsets.MonthEnd(1)).strftime("%Y-%m")
    print(f"=== 業種モメンタム（{asof:%Y-%m-%d} 確定月末時点 → {nxt} 月の保有）===")
    show = df.copy()
    for c in ("12-1ヶ月", "直近12ヶ月", "直近1ヶ月"):
        show[c] = show[c].map(lambda v: f"{v:+.1%}")
    print(show.to_string())
    print(f"\n参考: SPY の12-1ヶ月 = {df.attrs['spy_mom']:+.1%}")
    picks = list(df.index[: a.top])
    print(f"\n→ 保有: {', '.join(f'{s}({SECTORS[s]})' for s in picks)}  各 {100 / a.top:.0f}%")
    if a.hold is not None:
        hold = [h.upper() for h in a.hold]
        sell = [h for h in hold if h not in picks]
        buy = [p for p in picks if p not in hold]
        keep = [p for p in picks if p in hold]
        print(f"売り: {sell or 'なし'} / 買い: {buy or 'なし'} / 継続: {keep or 'なし'}"
              "（継続分も等金額に調整）")
    if a.backtest:
        print_backtest(backtest(px, a.top))


if __name__ == "__main__":
    main()
