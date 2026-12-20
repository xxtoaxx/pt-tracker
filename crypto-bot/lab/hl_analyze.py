"""勝者の取引履歴を分解: 銘柄、方向、メイカー比率、保有時間、勝率、損益比、時間帯。"""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent.parent / "data" / "hl"
summ = pd.read_csv(H / "pf_summary.csv").set_index("addr")
rows, epis_all = [], []
for f in sorted(glob.glob(str(H / "fills" / "*.json"))):
    a = Path(f).stem
    x = pd.DataFrame(json.load(open(f)))
    if x.empty:
        continue
    for k in ("px", "sz", "closedPnl", "fee", "startPosition"):
        x[k] = x[k].astype(float)
    x["t"] = pd.to_datetime(x.time, unit="ms")
    x = x.sort_values("time")
    x["notional"] = x.px * x.sz
    x["signed"] = np.where(x.side == "B", x.sz, -x.sz)
    x["endPos"] = x.startPosition + x.signed
    perp = x[~x.coin.str.startswith("@") & (x.coin != "PURR/USDC")]
    # エピソード（ポジションが0→0）
    ep = []
    for coin, g in perp.groupby("coin"):
        open_t, side, pnl, notion = None, None, 0.0, 0.0
        for r in g.itertuples():
            if abs(r.startPosition) < 1e-12 and abs(r.endPos) > 1e-12:
                open_t, side, pnl, notion = r.t, np.sign(r.endPos), 0.0, 0.0
            if open_t is not None:
                pnl += r.closedPnl - r.fee
                notion = max(notion, abs(r.endPos) * r.px)
                if abs(r.endPos) < 1e-9 or np.sign(r.endPos) != side:
                    ep.append(dict(addr=a, coin=coin, open=open_t, close=r.t, side=side, pnl=pnl, notional=notion,
                                   hold_h=(r.t - open_t).total_seconds() / 3600))
                    open_t = None
                    if abs(r.endPos) > 1e-12:
                        open_t, side, pnl, notion = r.t, np.sign(r.endPos), 0.0, 0.0
    ep = pd.DataFrame(ep)
    if ep.empty:
        continue
    epis_all.append(ep)
    days = (x.t.max() - x.t.min()).days + 1
    opens = perp[perp.dir.str.startswith("Open")]
    top = (perp.groupby("coin").notional.sum() / perp.notional.sum()).sort_values(ascending=False)
    rows.append(dict(addr=a[:10], days_cov=days, fills=len(x), eps=len(ep),
                     maker=round((~x.crossed).mean() * 100), long_pct=round((ep.side > 0).mean() * 100),
                     top_coins=",".join(f"{c}:{v*100:.0f}" for c, v in top.head(3).items()),
                     hold_med_h=round(ep.hold_h.median(), 1), hold_mean_h=round(ep.hold_h.mean(), 1),
                     win=round((ep.pnl > 0).mean() * 100), payoff=round(ep[ep.pnl > 0].pnl.mean() / -ep[ep.pnl < 0].pnl.mean(), 2) if (ep.pnl < 0).any() else np.nan,
                     pnl_m=round(ep.pnl.sum() / 1e6, 2), pnl_long_m=round(ep[ep.side > 0].pnl.sum() / 1e6, 2), pnl_short_m=round(ep[ep.side < 0].pnl.sum() / 1e6, 2),
                     top10_share=round(ep.pnl.nlargest(10).sum() / max(1, ep.pnl.sum()) * 100), calmar=round(summ.loc[a, "calmar"], 1)))
R = pd.DataFrame(rows)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 40)
print(R.to_string(index=False))
E = pd.concat(epis_all)
E.to_csv(H / "episodes.csv", index=False)
R.to_csv(H / "traders.csv", index=False)
