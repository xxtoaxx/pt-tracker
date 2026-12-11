"""Claude の独自探索（事前登録した仮説ファミリーを一括で検証し、試行数を正直に数える）。

手順（結果を見る前に決めたもの）:
  1. 開発期間（〜2025-12-31）だけを使う。2026年以降のデータは読み込み後に切り捨てる。
  2. 「探索用」= BTC/ETH/XRP、「検証用」= bitbank の他の約20銘柄（同じく開発期間のみ）。
  3. 候補は下の FAMILIES に全部列挙し、全変種を数える（＝多重検定の N）。
  4. 選抜は「検証用銘柄での成績」で行う（探索用3銘柄で選ぶと過剰最適化になるため）。
  5. 選ばれた1つだけを lab.evaluate に提出する。

指標: シャープ差（戦略 − B&H、年率）。B&H と同じ物差しにするため、全期間で比較（助走期間はポジション0）。

python -m lab.research
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from bot import data as bd

DEV_END = pd.Timestamp("2025-12-31 23:59", tz="UTC")
EXPLORE = ["btc_jpy", "eth_jpy", "xrp_jpy"]
VALIDATE = ["ltc", "bcc", "xlm", "mona", "bat", "link", "dot", "doge", "ada", "avax", "matic",
            "qtum", "omg", "xym", "mkr", "bnb", "sand", "enj", "chz", "mana", "ape", "grt"]
VALIDATE = [p + "_jpy" for p in VALIDATE]
COST = 0.0015
MIN_DAYS = 500


# ---------------------------------------------------------------- 部品
def vol(c: pd.Series, n: int) -> pd.Series:
    return np.log(c).diff().rolling(n, min_periods=n).std() * np.sqrt(365)


def deadband(target: np.ndarray, band: float, relative: bool) -> np.ndarray:
    pos = np.zeros_like(target)
    cur = 0.0
    for i, t in enumerate(target):
        if np.isnan(t):
            t = 0.0
        if t == 0.0:
            cur = 0.0
        elif cur == 0.0:
            cur = t
        else:
            d = abs(t - cur) / cur if relative else abs(t - cur)
            if d >= band:
                cur = t
        pos[i] = cur
    return pos


def trend_sma(c: pd.Series, wins) -> pd.Series:
    s = sum((c > c.rolling(w, min_periods=w).mean()).astype(float) for w in wins) / len(wins)
    return s.where(c.rolling(max(wins), min_periods=max(wins)).mean().notna(), 0.0)


def trend_tsmom(c: pd.Series, wins) -> pd.Series:
    s = sum((c / c.shift(w) - 1 > 0).astype(float) for w in wins) / len(wins)
    return s.where(c.shift(max(wins)).notna(), 0.0)


def vol_scale(c: pd.Series, mode: str, tv: float) -> pd.Series:
    v = vol(c, 20)
    if mode == "none":
        return pd.Series(1.0, index=c.index).where(v.notna(), 0.0)
    if mode == "abs":          # 固定の目標ボラ（Gemini 案）
        target = tv
    else:                      # 銘柄自身の過去1年の中央値ボラ × tv（銘柄ごとに自動調整）
        target = v.rolling(365, min_periods=180).median() * tv
    return (target / v).clip(0, 1).fillna(0.0)


# ---------------------------------------------------------------- 仮説ファミリー（事前登録）
def families():
    """(ファミリー名, 変種名, 関数)。ファミリーの意味:
    A: ボラ調整だけ（Moreira-Muir 2017）。トレンド判定なし
    B: トレンドだけ（SMA 多期間 / 時系列モメンタム）
    C: トレンド × 固定目標ボラ（Gemini 本命の系統）
    D: トレンド × 銘柄別の相対目標ボラ（XRP のような高ボラ銘柄で縮みすぎる問題への対処）
    E: 上昇局面の強さ（52週高値からの距離、George-Hwang 2004 の暗号資産版）
    """
    out = []
    for tv in (0.8, 1.0):
        out.append(("A", f"relvol{tv}", lambda c, tv=tv: vol_scale(c, "rel", tv)))
    for wins in ((20, 60, 120), (50, 100, 200)):
        out.append(("B", f"sma{wins}", lambda c, w=wins: trend_sma(c, w)))
        out.append(("B", f"tsmom{wins}", lambda c, w=wins: trend_tsmom(c, w)))
    for wins in ((20, 60, 120),):
        for tv in (0.5, 0.8):
            out.append(("C", f"sma{wins}_abs{tv}", lambda c, w=wins, tv=tv: trend_sma(c, w) * vol_scale(c, "abs", tv)))
    for wins in ((20, 60, 120), (50, 100, 200)):
        for tv in (0.8, 1.0):
            for kind, f in (("sma", trend_sma), ("tsmom", trend_tsmom)):
                out.append(("D", f"{kind}{wins}_rel{tv}",
                            lambda c, w=wins, tv=tv, f=f: f(c, w) * vol_scale(c, "rel", tv)))
    for thr in (0.7, 0.85):
        out.append(("E", f"near52wHigh{thr}",
                    lambda c, thr=thr: (c >= thr * c.rolling(365, min_periods=365).max()).astype(float)))
    return out


# ---------------------------------------------------------------- 評価
def load_dev(pair: str) -> pd.Series | None:
    try:
        d = bd.load(pair, "1day")
    except Exception:  # noqa: BLE001
        return None
    c = d["close"][d.index <= DEV_END].astype(float)
    return c if len(c) >= MIN_DAYS else None


def evaluate(c: pd.Series, fn) -> dict:
    tgt = fn(c).reindex(c.index).fillna(0).clip(0, 1).to_numpy()
    pos = pd.Series(deadband(tgt, 0.25, relative=True), index=c.index)
    r = c.pct_change().fillna(0)
    held = pos.shift(1).fillna(0)
    strat = held * r - pos.diff().abs().fillna(pos.iloc[0]) * COST
    sr = lambda x: x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else 0.0
    eq, beq = (1 + strat).cumprod(), (1 + r).cumprod()
    return {"d_sharpe": sr(strat) - sr(r), "sharpe": sr(strat), "bh": sr(r),
            "dd": (eq / eq.cummax() - 1).min(), "bh_dd": (beq / beq.cummax() - 1).min(),
            "expo": held.mean()}


def main() -> None:
    data = {p: load_dev(p) for p in EXPLORE + VALIDATE}
    data = {p: c for p, c in data.items() if c is not None}
    val = [p for p in VALIDATE if p in data]
    fams = families()
    print(f"検証用銘柄 {len(val)}本: {', '.join(p[:-4] for p in val)}")
    print(f"変種の数 N = {len(fams)}（多重検定の補正に使う）\n")
    rows = []
    for fam, name, fn in fams:
        res = {p: evaluate(data[p], fn) for p in EXPLORE + val}
        dv = np.array([res[p]["d_sharpe"] for p in val])
        rows.append({
            "fam": fam, "name": name,
            **{p[:3]: res[p]["d_sharpe"] for p in EXPLORE},
            "val_median": np.median(dv), "val_win": (dv > 0).mean(),
            "val_dd_improve": np.median([res[p]["dd"] - res[p]["bh_dd"] for p in val]),
            "expo": np.median([res[p]["expo"] for p in val]),
        })
    t = pd.DataFrame(rows).sort_values("val_median", ascending=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    t.to_csv("lab/research_results.csv", index=False)


if __name__ == "__main__":
    main()
