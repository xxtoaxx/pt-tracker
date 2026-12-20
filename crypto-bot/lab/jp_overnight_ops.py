"""TOPIX オーバーナイト 実運用シミュレーション（J-Quants 2024-09〜2026-09）。
A 現物 交互: 1306と1348を日替わり（差金決済回避）。引成買い→翌寄成売り。手数料0。
B 信用買い 1306: 買方金利 年2.8%を暦日数で控除（金曜→月曜は3日）。
C ただ持つ 1306。 D 日経レバ1570 夜間（参考）。
"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
def ld(c):
    x = pd.read_csv(D / f"{c}.csv", parse_dates=["Date"]).set_index("Date")
    return x.AdjO, x.AdjC
o6, c6 = ld("13060"); o8, c8 = ld("13480"); o70, c70 = ld("15700")
on6 = (o6 / c6.shift(1) - 1).dropna(); on8 = (o8 / c8.shift(1) - 1).reindex(on6.index)
alt = pd.Series(np.where(np.arange(len(on6)) % 2 == 0, on6, on8), index=on6.index)
days = on6.index.to_series().diff().dt.days.fillna(1)
marg = on6 - 0.028 / 365 * days
bh = c6.pct_change().reindex(on6.index)
lev = (o70 / c70.shift(1) - 1).reindex(on6.index)
def st(s, nm):
    w = (1 + s).cumprod(); yrs = len(s) / 245
    yr = s.groupby(s.index.year).apply(lambda v: (1 + v).prod() - 1) * 100
    print(f"{nm}: 年率 {(w.iloc[-1]**(1/yrs)-1)*100:.1f}% ボラ {s.std()*np.sqrt(245)*100:.1f}% SR {s.mean()/s.std()*np.sqrt(245):.2f} 最大下落 {(w/w.cummax()-1).min()*100:.1f}% 勝率 {(s>0).mean()*100:.0f}% | 年別 {yr.round(1).to_dict()}")
print(f"期間 {on6.index[0].date()}〜{on6.index[-1].date()} {len(on6)}日")
st(alt, "A 現物交互 夜間")
st(marg, "B 信用 夜間(金利後)")
st(bh, "C ただ持つ")
st(on6, "参考 1306 夜間のみ")
st(lev, "D 1570 夜間")
print("1306と1348の夜間相関", round(on6.corr(on8), 3), "平均差", round((on6 - on8).mean() * 1e4, 2), "bp")
# 悪い日
w = pd.DataFrame({"夜間": alt, "B&H": bh})
print("最悪5夜:", (alt.nsmallest(5) * 100).round(2).to_dict())
print("B&H最悪5日:", (bh.nsmallest(5) * 100).round(2).to_dict())
