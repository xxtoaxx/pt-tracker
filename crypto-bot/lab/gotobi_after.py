"""五十日 仲値後の売り（ユーザー提案、追加試行）: 9:55 売り → 10:00/10:15/10:30/11:00/12:00/15:00 買い戻し。往復0.3銭。開発〜2025。"""
import numpy as np, pandas as pd
import lab.gotobi as g
H = ("09:55", "10:00", "10:15", "10:30", "11:00", "12:00", "15:00")
rows = []
for d in g.days:
    if not g.bizday(d):
        continue
    rows.append(dict(d=pd.Timestamp(d), g=d in g.G, **{h: g.px(d, h) for h in H}))
r = pd.DataFrame(rows).dropna().set_index("d").loc[:"2025"]
for h in H[1:]:
    print(f"=== 9:55売り→{h}買戻し")
    for lab_, m in (("2005-12", r.index.year <= 2012), ("2013-19", (r.index.year >= 2013) & (r.index.year <= 2019)), ("2020-25", r.index.year >= 2020)):
        a = r[m]
        for nm, mk in (("五十日", a.g), ("他の日", ~a.g)):
            s = (a["09:55"] - a[h])[mk] - 0.003
            print(f"  {lab_} {nm}: n {len(s)} ネット {s.mean()*100:.2f}銭 t {s.mean()/s.std()*np.sqrt(len(s)):.2f} 勝率 {(s>0).mean()*100:.0f}%")
