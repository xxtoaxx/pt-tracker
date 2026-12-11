"""案F（BTC地合い × 自銘柄ボラ）の頑健性チェック。選抜はしない（近傍が全部良いかを見るだけ）。"""
import numpy as np
import pandas as pd

from .research import EXPLORE, VALIDATE, COST, load_dev, trend_sma, vol_scale, deadband

SR = lambda x: x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else 0.0


def run(c, btc, wins, tv, band):
    gate = trend_sma(btc, wins).reindex(c.index).fillna(0)
    tgt = (gate * vol_scale(c, "abs", tv)).clip(0, 1).to_numpy()
    pos = pd.Series(deadband(tgt, band, True), index=c.index)
    r = c.pct_change().fillna(0)
    return pos.shift(1).fillna(0) * r - pos.diff().abs().fillna(pos.iloc[0]) * COST, r


def main() -> None:
    data = {p: load_dev(p) for p in EXPLORE + VALIDATE}
    data = {p: c for p, c in data.items() if c is not None}
    btc = data["btc_jpy"]
    rows = []
    for wins in ((15, 45, 90), (20, 60, 120), (30, 90, 180)):
        for tv in (0.5, 0.65, 0.8, 1.0):
            for band in (0.1, 0.25, 0.4):
                d = {}
                for p, c in data.items():
                    s, r = run(c, btc, wins, tv, band)
                    d[p] = SR(s) - SR(r)
                val = [d[p] for p in VALIDATE if p in d]
                rows.append({"wins": wins, "tv": tv, "band": band, **{p[:3]: d[p] for p in EXPLORE},
                             "val_med": np.median(val), "val_win": np.mean(np.array(val) > 0)})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("近傍36通り: 3銘柄すべてプラスの割合", ((t.btc > 0) & (t.eth > 0) & (t.xrp > 0)).mean().round(2),
          "/ 検証銘柄の中央値プラスの割合", (t.val_med > 0).mean().round(2))
    print(t.groupby("wins")[["btc", "eth", "xrp", "val_med", "val_win"]].mean().round(3))
    print(t.groupby("tv")[["btc", "eth", "xrp", "val_med"]].mean().round(3))
    print(t.groupby("band")[["btc", "eth", "xrp", "val_med"]].mean().round(3))
    print("\n== 期間別（基準設定 20/60/120, tv0.8, band0.25）シャープ: 戦略 / B&H")
    for p in EXPLORE:
        s, r = run(data[p], btc, (20, 60, 120), 0.8, 0.25)
        for a, b in (("2017", "2019"), ("2020", "2021"), ("2022", "2023"), ("2024", "2025")):
            ss, rr = s[a:b], r[a:b]
            if len(ss) > 200:
                print(f"  {p[:3]} {a}-{b}: {SR(ss):5.2f} / {SR(rr):5.2f}")


if __name__ == "__main__":
    main()
