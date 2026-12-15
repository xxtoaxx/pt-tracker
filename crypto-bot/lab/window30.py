"""30分（5分足6本）の一方向の動き：①取れるか ②事前・途中で見つけられるか.

窓 = 9:30起点の重ならない30分区間（13本/日）。一方向度 ER = |窓の終値-始値| / Σ|5分足の変化|。
①後知恵: ER≥0.6 の窓の中だけ前足ドテン → 窓の値幅のうち何%取れるか
②予測: 直前の窓が ER≥0.6 のとき、次の窓も同じ向きか／次の窓で順張りドテンの損益
約定は確認した足の次の足の始値。費用 0 / 0.02%。
"""
import sys
import numpy as np
import pandas as pd
from datetime import time
from lab.intraday_data import fetch
from lab.premarket_select import pnl_late

TH = 0.6


def main(syms):
    rows = []
    for s in syms:
        d = fetch(s)
        d = d[(d.index.time >= time(9, 30)) & (d.index.time < time(16, 0))]
        for day, g in d.groupby(d.index.normalize()):
            if len(g) != 78:
                continue
            o, h, l, c = (g[x].to_numpy() for x in ("open", "high", "low", "close"))
            prev = None
            for w in range(13):
                a, b = w * 6, w * 6 + 6
                mv = np.abs(np.diff(np.r_[o[a], c[a:b]])).sum()
                ret = c[b - 1] / o[a] - 1
                er = abs(c[b - 1] - o[a]) / mv if mv > 0 else 0
                # 窓内ドテン（直前の足を参照するため1本前から渡す、最初の本は様子見）
                lo = max(a - 1, 0)
                act = np.zeros(b - lo, bool); act[(a - lo) + 1:] = True
                seg = (o[lo:b], h[lo:b], l[lo:b], c[lo:b])
                r = {"sym": s, "day": day, "w": w, "er": er, "ret": ret}
                for cost in (0.0, 0.0002):
                    r[f"both{cost}"] = pnl_late(*seg, act, True, True, cost)
                    if prev is not None and prev[0] >= TH:
                        up = prev[1] > 0
                        r[f"fol{cost}"] = pnl_late(*seg, act, up, not up, cost)
                r["prev_er"] = prev[0] if prev else np.nan
                r["prev_ret"] = prev[1] if prev else np.nan
                rows.append(r)
                prev = (er, ret)
    t = pd.DataFrame(rows)
    t.to_csv("lab/window30.csv", index=False)
    pd.set_option("display.width", 200)
    print("① 後知恵: 一方向の30分窓（ER≥0.6）")
    for s, g in t.groupby("sym"):
        x = g[g.er >= TH]
        print(f"{s:5s} 1日あたり{len(x)/g.day.nunique():.1f}回  窓の値幅{x.ret.abs().mean()*1e4:5.1f}bp  "
              f"ドテンで取れた(費用0){x['both0.0'].mean()*1e4:5.1f}bp  (費用2bp){x['both0.0002'].mean()*1e4:5.1f}bp  "
              f"取れた割合{x['both0.0'].mean()/x.ret.abs().mean()*100:4.0f}%")
    print("\n② 途中で見つける: 直前30分がER≥0.6 → 次の30分")
    for s, g in t.groupby("sym"):
        x = g[(g.prev_er >= TH) & (g.w > 0)]
        base = (g[g.w > 0].er >= TH).mean()
        cont = (np.sign(x.ret) == np.sign(x.prev_ret)).mean()
        f0, f2 = x["fol0.0"], x["fol0.0002"]
        print(f"{s:5s} 回数{len(x):4d}  次も一方向{(x.er>=TH).mean()*100:4.1f}%(普段{base*100:4.1f}%)  "
              f"次も同じ向き{cont*100:4.1f}%  順張りドテン(費用0){f0.mean()*1e4:6.1f}bp t={f0.mean()/f0.std()*np.sqrt(len(f0)):5.2f}  "
              f"(費用2bp){f2.mean()*1e4:6.1f}bp")


if __name__ == "__main__":
    main(sys.argv[1:] or "SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split())
