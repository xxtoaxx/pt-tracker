"""五十日 直前エントリー（ユーザー提案、追加試行）: 9:30/9:45/9:50/9:54 買い → 9:55 売り。コスト往復0.3銭。開発〜2025。"""
import numpy as np, pandas as pd
import lab.gotobi as g
o, G, bizday, px = g.o, g.G, g.bizday, g.px
rows = []
for d in g.days:
    if not bizday(d):
        continue
    p = {h: px(d, h) for h in ("09:30", "09:45", "09:50", "09:54", "09:55")}
    rows.append(dict(d=pd.Timestamp(d), g=d in G, **p))
r = pd.DataFrame(rows).dropna().set_index("d").loc[:"2025"]
for h in ("09:30", "09:45", "09:50", "09:54"):
    print(f"=== {h}→9:55")
    for lab_, m in (("2005-12", r.index.year <= 2012), ("2013-19", (r.index.year >= 2013) & (r.index.year <= 2019)), ("2020-25", r.index.year >= 2020)):
        a = r[m]
        for nm, mk in (("五十日", a.g), ("他の日", ~a.g)):
            s = (a["09:55"] - a[h])[mk]
            gross = s.mean() * 100
            net = s - 0.003
            print(f"  {lab_} {nm}: n {len(s)} グロス {gross:.2f}銭 ネット {net.mean()*100:.2f}銭 t {net.mean()/net.std()*np.sqrt(len(net)):.2f} 勝率 {(net>0).mean()*100:.0f}%")
