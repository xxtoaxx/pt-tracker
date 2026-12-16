"""research4: research4_plan.md の P1〜P6。開発期間〜2025。"""
import numpy as np
import pandas as pd
from lab.research3 import D, END, ff

rf_d = ff("F-F_Research_Data_Factors_daily.csv").rf
C1 = 0.0005  # 片道
UNIV = ["SPY", "QQQ", "IWM", "EFA", "EEM", "EWJ", "EWG", "EWU", "EWZ", "FXI", "EWY", "EWT", "EWA", "EWC",
        "TLT", "IEF", "SHY", "TIP", "LQD", "HYG", "EMB", "GLD", "SLV", "USO", "UNG", "DBA", "DBB", "DBC",
        "UUP", "FXE", "FXY", "FXA", "FXB", "FXC", "FXF", "VNQ"]
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


def ld(s):
    return pd.read_csv(D / "stocks" / f"{s}.csv", parse_dates=["date"]).set_index("date").loc[:END]


def perf(r, name, bench=None):
    r = r.dropna()
    f = rf_d.reindex(r.index).fillna(0)
    w = (1 + r).cumprod()
    yrs = len(r) / 252
    o = {"名前": name, "期間": f"{r.index[0]:%Y}-{r.index[-1]:%Y}", "年率%": round((w.iloc[-1] ** (1 / yrs) - 1) * 100, 2),
         "ボラ%": round(r.std() * np.sqrt(252) * 100, 1), "シャープ": round((r - f).mean() / (r - f).std() * np.sqrt(252), 2),
         "最大下落%": round((w / w.cummax() - 1).min() * 100, 1)}
    for a, b in (("〜2008", r.index.year <= 2008), ("2009〜", r.index.year >= 2009)):
        x = (r - f)[b]
        o["SR" + a] = round(x.mean() / x.std() * np.sqrt(252), 2) if len(x) > 250 else np.nan
    if bench is not None:
        o["SPY相関"] = round(r.corr(bench.reindex(r.index)), 2)
    yr = r.groupby(r.index.year).apply(lambda v: (1 + v).prod() - 1)
    for y in (2008, 2020, 2022):
        o[f"{y}%"] = round(yr.get(y, np.nan) * 100, 1)
    return o


spy = ld("SPY")
spyr = spy.close.pct_change()
res = []
res.append(perf(spyr, "SPY ただ持つ", spyr))

# P1 パニック逆張り
z = spyr / spyr.rolling(60).std().shift(1)
sig = z < -2.5
rows = []
for s in ["SPY", "QQQ", "IWM"] + SECT:
    x = ld(s)
    mu = x.close.pct_change().mean()
    for d in sig[sig].index:
        i = x.index.searchsorted(d)
        if i + 6 < len(x) and x.index[i] == d:
            rows.append((s, x.index[i + 1], x.open.iloc[i + 6] / x.open.iloc[i + 1] - 1 - mu * 5 - 2 * C1))
p1 = pd.DataFrame(rows, columns=["s", "d", "ex"])
print("P1 パニック日数", int(sig.sum()))
for a, b in (("〜2008", p1.d.dt.year <= 2008), ("2009〜", p1.d.dt.year >= 2009), ("全", p1.d.notna())):
    e = p1[b].groupby("d").ex.mean()
    print(f"  P1 {a}: イベント {len(e)} 平均超過 {e.mean()*1e4:.1f}bp t {e.mean()/e.std()*np.sqrt(len(e)):.2f} 勝率 {(e>0).mean()*100:.0f}%")

# 共通: 多資産
px = pd.concat({s: ld(s).close for s in UNIV}, axis=1)
R = px.pct_change()
vol = R.rolling(60).std() * np.sqrt(252)


def portfolio(W, name, tgt=0.10):
    W = W.reindex(R.index).ffill()
    raw = (W.shift(1) * R).sum(axis=1, min_count=1)
    # ポートフォリオ ボラ目標（60日実現、上限3倍）
    pv = raw.rolling(60).std() * np.sqrt(252)
    k = (tgt / pv).clip(upper=3).shift(1) if tgt else 1
    Wk = W.shift(1).mul(k, axis=0) if tgt else W.shift(1)
    gross = (Wk * R).sum(axis=1, min_count=1)
    turn = Wk.diff().abs().sum(axis=1)
    net = gross - turn * C1 + (1 - Wk.sum(axis=1).clip(upper=1)).clip(lower=0) * rf_d.reindex(R.index).fillna(0)
    return perf(net.loc["1997":], name, spyr)


me = px.resample("ME").last()
m12 = me / me.shift(12) - 1
iv = (1 / vol).resample("ME").last()
avail = m12.notna() & iv.notna()
n = avail.sum(axis=1)
# P2 TSMOM
for nm, sgn in (("P2 TSMOM ロング/ショート", np.sign(m12)), ("P2 TSMOM ロングのみ", (m12 > 0).astype(float))):
    W = (sgn * iv).where(avail).div(n, axis=0)
    W = W.div(W.abs().sum(axis=1), axis=0).fillna(0) * 1.0  # 総エクスポージャ1、後でボラ目標
    res.append(portfolio(W, nm))
Wb = iv.where(avail)
Wb = Wb.div(Wb.sum(axis=1), axis=0).fillna(0)
res.append(portfolio(Wb, "対照 多資産 逆ボラ常時ロング"))

# P3 ドンチャン 55/20
pos = pd.DataFrame(0.0, index=px.index, columns=UNIV)
for s in UNIV:
    c = px[s]
    hi55, lo55 = c.rolling(55).max().shift(1), c.rolling(55).min().shift(1)
    hi20, lo20 = c.rolling(20).max().shift(1), c.rolling(20).min().shift(1)
    p = np.zeros(len(c)); cur = 0
    cv, a, b, e, f_ = c.values, hi55.values, lo55.values, hi20.values, lo20.values
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        if cur == 0:
            cur = 1 if cv[i] > a[i] else (-1 if cv[i] < b[i] else 0)
        elif cur == 1 and cv[i] < f_[i]:
            cur = -1 if cv[i] < b[i] else 0
        elif cur == -1 and cv[i] > e[i]:
            cur = 1 if cv[i] > a[i] else 0
        p[i] = cur
    pos[s] = p
ivd = 1 / vol
Wd = (pos * ivd).where(ivd.notna(), 0)
Wd = Wd.div(ivd.notna().sum(axis=1), axis=0)
Wd = Wd.div(Wd.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * (pos != 0).sum(axis=1).div(ivd.notna().sum(axis=1).replace(0, np.nan), axis=0).fillna(0).values[:, None]
res.append(portfolio(Wd, "P3 ドンチャン55/20"))

# P4 オーバーナイト
for s in ["SPY", "QQQ", "IWM"]:
    x = ld(s)
    on = x.open / x.close.shift(1) - 1
    idr = x.close / x.open - 1
    for cst in (0.0002, 0.0005):
        r = (on - cst).loc["1997":]
        print(f"  P4 {s} 夜間 往復{cst*1e4:.0f}bp: 年率 {((1+r).prod()**(252/len(r))-1)*100:.1f}% SR {r.mean()/r.std()*np.sqrt(252):.2f} | 2009〜 SR {r.loc['2009':].mean()/r.loc['2009':].std()*np.sqrt(252):.2f}  (日中のみ参考 SR {idr.loc['1997':].mean()/idr.loc['1997':].std()*np.sqrt(252):.2f})")

# P5 ボラ管理
rv = spyr.rolling(21).var()
k = (spyr.var() / rv).clip(upper=2).resample("ME").last().reindex(spyr.index).ffill().shift(1)
k = k * (spyr.std() / (k * spyr).std())  # 平均リスクをB&Hと揃える
p5 = k * spyr - k.diff().abs() * C1 + (1 - k).clip(lower=0) * rf_d.reindex(spyr.index).fillna(0)
res.append(perf(p5.loc["1994":], "P5 ボラ管理SPY", spyr))

# P6 リスクパリティ
rp = ["SPY", "TLT", "GLD", "DBC"]
ivm = iv[rp].dropna()
Wrp = ivm.div(ivm.sum(axis=1), axis=0)
Wrp = Wrp.reindex(columns=UNIV).fillna(0)
res.append(portfolio(Wrp, "P6 リスクパリティ 10%ボラ目標"))
res.append(portfolio(Wrp, "P6 リスクパリティ レバなし", tgt=None))
res.append(perf(R[rp].dropna().mean(axis=1), "対照 4資産均等", spyr))

pd.set_option("display.width", 250)
print(pd.DataFrame(res).to_string(index=False))
