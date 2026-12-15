"""「上位足が同じ方向のときだけ、下位足の前足ベースで売買」の検証（事前登録）。

ユーザーの手法を式にしたもの:
  各時間足の『前足ベースのトレンド状態』
      上昇 = 終値が前足の高値を上抜けた → 次に終値が前足の安値を割るまで上昇のまま
      下降 = 終値が前足の安値を割った   → 次に終値が前足の高値を上抜けるまで下降のまま
  売買（執行足 E、上位足 H1/H2）
      買い: H1・H2 が上昇 かつ E が上昇 → 持つ。どれかが崩れたら手仕舞い
      売り: H1・H2 が下降 かつ E が下降 → 空売り（株のみ。仮想通貨は現物なので買いのみ）
  約定: 足の終値で判断し、その終値で約定（24時間市場・引け注文を想定）。上位足は「確定済みの足」だけを見る。

比較（同じコストで）:
  B&H           買って持つだけ
  上位足だけ     H1・H2 が上昇の間ずっと持つ（下位足のタイミングを使わない）
  下位足だけ     E の前足ベース状態だけで売買（上位足の確認なし）
  MTF前足       ユーザーの手法
  → MTF前足 が「上位足だけ」に勝てば、下位足の前足ベース売買に意味がある。

python -m lab.mtf_prior_bar
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bot import data as bd
from bot import stocks_data as sd

DEV_END = pd.Timestamp("2025-12-31 23:59", tz="UTC")
RULE = {"4hour": "4h", "1day": "1D", "1week": "W-SUN", "1month": "MS", "D": "1D", "W": "W-FRI", "M": "ME"}


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = df[["open", "high", "low", "close"]].astype(float)
    o = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return o


def pb_state(df: pd.DataFrame) -> pd.Series:
    """前足ベースのトレンド状態（+1 上昇 / -1 下降 / 0 未確定）。足の確定時点の値。"""
    df = df.astype(float)
    c, ph, pl = df["close"].to_numpy(), df["high"].shift(1).to_numpy(), df["low"].shift(1).to_numpy()
    st, cur = np.zeros(len(df)), 0.0
    for i in range(len(df)):
        if c[i] > ph[i]:
            cur = 1.0
        elif c[i] < pl[i]:
            cur = -1.0
        st[i] = cur
    return pd.Series(st, index=df.index)


def higher_state_on(e_index: pd.DatetimeIndex, h: pd.DataFrame, rule: str) -> pd.Series:
    """上位足の状態を、執行足の各足の『終わりの時点』で確定済みのものだけ割り当てる。"""
    st = pb_state(h)
    ends = st.index + pd.tseries.frequencies.to_offset(rule) if not rule.endswith("E") else st.index
    if rule.endswith("E"):           # 月末ラベル（ME）は足の終わり＝ラベル日の終わり
        ends = st.index + pd.Timedelta(days=1)
    s = pd.Series(st.to_numpy(), index=ends)
    return s.reindex(s.index.union(e_index)).ffill().reindex(e_index).fillna(0.0)


def run(e: pd.DataFrame, hs: list[pd.Series], cost: float, short: bool, bpy: float) -> dict:
    es = pb_state(e)
    # 執行足 t の終わり時点 = 次の足の始まり。ここでは e.index は足の始まりなので1本ずらした時刻で上位足を見る
    up_h = np.logical_and.reduce([h > 0 for h in hs])
    dn_h = np.logical_and.reduce([h < 0 for h in hs])
    variants = {
        "上位足だけ": np.where(up_h, 1.0, np.where(dn_h & short, -1.0, 0.0)),
        "下位足だけ": np.where(es > 0, 1.0, np.where((es < 0) & short, -1.0, 0.0)),
        "MTF前足": np.where(up_h & (es > 0), 1.0, np.where(dn_h & (es < 0) & short, -1.0, 0.0)),
        "B&H": np.ones(len(e)),
    }
    r = e["close"].pct_change().fillna(0).to_numpy()
    out = {}
    for k, pos in variants.items():
        pos = pd.Series(pos, index=e.index)
        held = pos.shift(1).fillna(0).to_numpy()
        turn = pos.diff().abs().fillna(abs(pos.iloc[0])).to_numpy()
        s = held * r - turn * cost
        sd_ = s.std()
        eq = np.cumprod(1 + s)
        yrs = len(s) / bpy
        out[k] = {"sharpe": s.mean() / sd_ * np.sqrt(bpy) if sd_ > 0 else 0.0,
                  "cagr": eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 else -1.0,
                  "dd": (eq / np.maximum.accumulate(eq) - 1).min(),
                  "trades_yr": turn.sum() / 2 / yrs, "expo": np.abs(held).mean()}
    return out


def setups_crypto():
    for pair in ("btc_jpy", "eth_jpy", "xrp_jpy"):
        b4 = bd.load(pair, "4hour")
        b4 = b4[b4.index <= DEV_END][["open", "high", "low", "close"]].astype(float)
        d1 = resample(b4, "1D")
        yield pair, "4時間足（上位: 日足・週足）", b4, [(d1, "1D"), (resample(b4, "W-SUN"), "W-SUN")], 0.0015, False, 365 * 6
        yield pair, "日足（上位: 週足・月足）", d1, [(resample(b4, "W-SUN"), "W-SUN"), (resample(b4, "MS"), "MS")], 0.0015, False, 365


def setups_stocks():
    for group in ("index", "leaders", "fallen"):
        for sym in sd.UNIVERSE[group]:
            try:
                d = sd.load(sym)
            except Exception:  # noqa: BLE001
                continue
            d = d[["open", "high", "low", "close"]].astype(float)
            d.index = pd.to_datetime(d.index, utc=True)
            d = d[d.index <= DEV_END]
            w, m = resample(d, "W-SAT"), resample(d, "MS")   # 週 = 土曜始まり→月〜金が1本
            for short in (False, True):
                lab = "買いのみ" if not short else "買い＋空売り"
                yield (group, sym), f"日足（上位: 週足・月足）{lab}", d, [(w, "W-SAT"), (m, "MS")], 0.0007, short, 252


def evaluate(gen) -> pd.DataFrame:
    rows = []
    for key, setup, e, hs, cost, short, bpy in gen:
        e = e.copy()
        # 執行足の各足の「終わり」時点で確定済みの上位足を割り当てる
        step = e.index.to_series().diff().median()
        hv = [higher_state_on(e.index + step, h, rule).to_numpy() for h, rule in hs]
        hv = [pd.Series(x, index=e.index) for x in hv]
        res = run(e, hv, cost, short, bpy)
        for k, v in res.items():
            rows.append({"key": key, "setup": setup, "rule": k, **v})
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 220)
    t = evaluate(setups_crypto())
    print("== 仮想通貨（〜2025年末、片道0.15%、買いのみ）")
    p = t.pivot_table(index=["key", "setup"], columns="rule", values=["sharpe", "cagr", "dd", "trades_yr"])
    for col in ("sharpe", "cagr", "dd", "trades_yr"):
        print(f"-- {col}")
        print(p[col][["B&H", "上位足だけ", "下位足だけ", "MTF前足"]].round(2).to_string())
    s = evaluate(setups_stocks())
    s["group"] = s["key"].map(lambda k: k[0])
    print("\n== 米国株・ETF 36銘柄（〜2025年末、片道0.07%）シャープの中央値 と『MTF前足 > 比較対象』の銘柄割合")
    for (g, setup), d in s.groupby(["group", "setup"]):
        piv = d.pivot_table(index="key", columns="rule", values="sharpe")
        print(f"{g:8s} {setup:22s} 中央値 " + " ".join(f"{k}:{piv[k].median():5.2f}" for k in ["B&H", "上位足だけ", "下位足だけ", "MTF前足"])
              + f" | MTF>B&H {np.mean(piv['MTF前足'] > piv['B&H']):.0%}  MTF>上位足だけ {np.mean(piv['MTF前足'] > piv['上位足だけ']):.0%}")
    t.to_csv("lab/mtf_prior_bar_crypto.csv", index=False)
    s.drop(columns="key").assign(sym=s["key"].map(lambda k: k[1])).to_csv("lab/mtf_prior_bar_stocks.csv", index=False)


if __name__ == "__main__":
    main()
