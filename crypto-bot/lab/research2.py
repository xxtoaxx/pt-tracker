"""探索その2（事前登録）: 銘柄をまたぐ仮説。

F: BTC の地合いフィルター。各銘柄は「BTC のトレンドが上向きのときだけ」持つ（アルトは BTC に遅れて動く）。
   サイズは自銘柄のボラ（固定目標0.8）。変種: BTC 判定 = SMA(20,60,120) / SMA(50,100,200)   → 2通り
G: 銘柄間の乗り換え（横断モメンタム、Liu-Tsyvinski-Wu 2022）。毎週、流動性のある銘柄から
   過去 L 日の上昇率上位 k 銘柄を等金額で持つ。BTC 地合いが下向きなら現金。
   変種: L ∈ {30, 90}, k ∈ {1, 3}                                                            → 4通り
比較: F は銘柄ごとに B&H と比較。G は「対象銘柄の等金額 B&H」「BTC の B&H」と比較。
全部で6通り（research.py の18通りと合わせて累計24）。

python -m lab.research2
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .research import DEV_END, EXPLORE, VALIDATE, COST, load_dev, trend_sma, vol_scale, deadband

SR = lambda x: x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else 0.0


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1, "sharpe": SR(r), "dd": (eq / eq.cummax() - 1).min()}


def family_f(data: dict, btc: pd.Series) -> pd.DataFrame:
    rows = []
    for wins in ((20, 60, 120), (50, 100, 200)):
        gate = trend_sma(btc, wins)
        res = {}
        for p, c in data.items():
            tgt = (gate.reindex(c.index).fillna(0) * vol_scale(c, "abs", 0.8)).clip(0, 1).to_numpy()
            pos = pd.Series(deadband(tgt, 0.25, True), index=c.index)
            r = c.pct_change().fillna(0)
            s = pos.shift(1).fillna(0) * r - pos.diff().abs().fillna(pos.iloc[0]) * COST
            res[p] = SR(s) - SR(r)
        val = [res[p] for p in VALIDATE if p in res]
        rows.append({"variant": f"F btc_gate{wins}", **{p[:3]: res[p] for p in EXPLORE},
                     "val_median": np.median(val), "val_win": np.mean(np.array(val) > 0)})
    return pd.DataFrame(rows)


def family_g(data: dict, btc: pd.Series) -> pd.DataFrame:
    px = pd.DataFrame(data).sort_index()
    ret = px.pct_change(fill_method=None)
    gate = (trend_sma(btc, (20, 60, 120)) > 0.5).reindex(px.index).fillna(False)
    rows = []
    rebal = px.index[px.index.dayofweek == 0]  # 毎週月曜（UTC）の終値で判定
    for L in (30, 90):
        mom = px / px.shift(L) - 1
        for k in (1, 3):
            w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
            cur = pd.Series(0.0, index=px.columns)
            for t in px.index:
                if t in rebal:
                    m = mom.loc[t].dropna()
                    m = m[px.loc[:t].notna().sum() >= 365]  # 上場1年未満は除外
                    cur = pd.Series(0.0, index=px.columns)
                    if gate.loc[t] and len(m) >= k:
                        cur[m.nlargest(k).index] = 1.0 / k
                w.loc[t] = cur
            held = w.shift(1).fillna(0)
            turn = w.diff().abs().sum(axis=1).fillna(0)
            r = (held * ret.fillna(0)).sum(axis=1) - turn * COST
            r = r[r.index >= px.index[365]]
            rows.append({"variant": f"G mom{L}d_top{k}", **stats(r), "expo": held.sum(axis=1).loc[r.index].mean()})
    ew = ret.loc[px.index[365]:].mean(axis=1).fillna(0)
    rows.append({"variant": "比較: 全銘柄 等金額B&H", **stats(ew), "expo": 1.0})
    b = btc.pct_change().loc[px.index[365]:].fillna(0)
    rows.append({"variant": "比較: BTC B&H", **stats(b), "expo": 1.0})
    return pd.DataFrame(rows)


def main() -> None:
    data = {p: load_dev(p) for p in EXPLORE + VALIDATE}
    data = {p: c for p, c in data.items() if c is not None}
    btc = data["btc_jpy"]
    pd.set_option("display.width", 200)
    print("== F: BTC 地合いフィルター（シャープ差 = 戦略 − B&H）")
    print(family_f(data, btc).round(3).to_string(index=False))
    print("\n== G: 銘柄間の乗り換え（週次）", data["btc_jpy"].index[365].date(), "〜 2025-12-31")
    print(family_g(data, btc).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
