"""gotobi_plan.md の G1〜G3。python -m lab.gotobi [--final]"""
import sys, calendar
import numpy as np, pandas as pd, jpholiday
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "histdata"
FINAL = "--final" in sys.argv
COST = 0.003  # 円 往復
fs = sorted(D.glob("USDJPY_*.csv"))
x = pd.concat(pd.read_csv(f, sep=";", header=None, names=["t", "o", "h", "l", "c", "v"]) for f in fs)
x["t"] = pd.to_datetime(x.t, format="%Y%m%d %H%M%S") + pd.Timedelta(hours=14)  # EST→JST
x = x.drop_duplicates("t").set_index("t").sort_index()
o = x.o


def bizday(d):
    return d.weekday() < 5 and not jpholiday.is_holiday(d) and not (d.month == 12 and d.day == 31) and not (d.month == 1 and d.day <= 3)


def gotobi_set(y0, y1):
    s = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for dd in (5, 10, 15, 20, 25, last):
                d = pd.Timestamp(y, m, dd).date()
                while not bizday(d):
                    d = d - pd.Timedelta(days=1)
                s.add(d)
    return s


days = sorted(set(o.index.date))
G = gotobi_set(2005, 2026)


def px(d, hhmm):
    t = pd.Timestamp(f"{d} {hhmm}")
    i = o.index.searchsorted(t)
    if i >= len(o) or o.index[i] - t > pd.Timedelta(minutes=3):
        return np.nan
    return o.iloc[i]


rows = []
for d in days:
    if not bizday(d):
        continue
    p830, p955, p1030 = px(d, "08:30"), px(d, "09:55"), px(d, "10:30")
    rows.append((pd.Timestamp(d), d in G, p955 - p830 - COST, p955 - p1030 - COST, p830))
r = pd.DataFrame(rows, columns=["d", "g", "g1", "g3", "p"]).dropna().set_index("d")
r = r.loc["2026"] if FINAL else r.loc[:"2025"]


def rep(name, s):
    s = s.dropna()
    bp = s / r.p.reindex(s.index) * 1e4
    return f"{name}: n {len(s)} 平均 {s.mean()*100:.2f}銭 ({bp.mean():.2f}bp) t {s.mean()/s.std()*np.sqrt(len(s)):.2f} 勝率 {(s>0).mean()*100:.0f}%"


periods = [("2026", r.index.year == 2026)] if FINAL else [("2005-12", r.index.year <= 2012), ("2013-19", (r.index.year >= 2013) & (r.index.year <= 2019)), ("2020-25", r.index.year >= 2020), ("全期間", r.index.year > 0)]
for lab_, m in periods:
    a = r[m]
    print(f"--- {lab_}")
    print("  " + rep("G1 五十日 8:30→9:55 買い", a.g1[a.g]))
    print("  " + rep("G2 非五十日 同時間 買い", a.g1[~a.g]))
    diff = a.g1[a.g].mean() - a.g1[~a.g].mean()
    se = np.sqrt(a.g1[a.g].var() / a.g.sum() + a.g1[~a.g].var() / (~a.g).sum())
    print(f"  G1−G2 差 {diff*100:.2f}銭 t {diff/se:.2f}")
    print("  " + rep("G3 五十日 9:55売り→10:30", a.g3[a.g]))
if not FINAL:
    y = r[r.g].g1.groupby(r[r.g].index.year).mean() * 100
    print("G1 年別(銭):", y.round(1).to_dict())
