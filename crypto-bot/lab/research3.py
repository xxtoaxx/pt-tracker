"""research3: 事前登録 H1〜H6 の検証（lab/research3_plan.md）。開発期間 〜2025-12-31。"""
import numpy as np
import pandas as pd
from datetime import time
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"
END = "2025-12-31"
pd.set_option("display.width", 220)


def ff(name):
    rows = []
    for line in open(D / "ff" / name, encoding="latin-1"):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and len(p[0]) == 8 and p[0].isdigit():
            rows.append(p[:5])
        elif rows and not (len(p[0]) == 8 and p[0].isdigit()):
            if len(rows) > 1000:
                break
    df = pd.DataFrame(rows, columns=["d", "mrf", "smb", "hml", "rf"])
    df.index = pd.to_datetime(df.d, format="%Y%m%d")
    df = df.drop(columns="d").astype(float) / 100
    df = df[df.mrf > -0.99]
    return pd.DataFrame({"ret": df.mrf + df.rf, "rf": df.rf}).loc[:END]


def stock(sym):
    s = pd.read_csv(D / "stocks" / f"{sym}.csv", parse_dates=["date"]).set_index("date")["close"]
    return s.loc[:END]


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def sharpe(r, rf=0):
    x = r - rf
    return x.mean() / x.std() * np.sqrt(252)


def cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


def calendar_flags(idx):
    s = pd.Series(idx, index=idx)
    ym = s.dt.to_period("M")
    pos = s.groupby(ym).cumcount() + 1
    cnt = s.groupby(ym).transform("count")
    from_end = cnt - pos + 1
    tom = (from_end == 1) | (pos <= 3)
    nxt = s.shift(-1)
    wd_gap = np.busday_count(s.values.astype("datetime64[D]")[:-1], nxt.values.astype("datetime64[D]")[:-1])
    pre = pd.Series(np.r_[wd_gap > 1, False], index=idx)
    winter = s.dt.month.isin([11, 12, 1, 2, 3, 4])
    return tom.values, pre.values, winter.values


def calendar_block(name, r, rf, cost=0.0):
    tom, pre, win = calendar_flags(r.index)
    ex = r - rf
    out = {}
    # H1 TOM: 日次超過リターンの差（TOM日 − それ以外）
    out["H1 TOM日 bp"] = ex[tom].mean() * 1e4
    out["H1 他の日 bp"] = ex[~tom].mean() * 1e4
    out["H1 t(差)"] = (ex[tom].mean() - ex[~tom].mean()) / np.sqrt(ex[tom].var() / tom.sum() + ex[~tom].var() / (~tom).sum())
    # TOM戦略: TOM日だけ保有、他は金利。売買は月2回（片道cost）
    entry = tom & ~np.r_[False, tom[:-1]]
    strat = np.where(tom, r, rf) - np.where(entry, 2 * cost, 0)
    strat = pd.Series(strat, index=r.index)
    out["H1 戦略シャープ"] = sharpe(strat, rf)
    out["B&H シャープ"] = sharpe(r, rf)
    lev = r.std() / strat.std()
    strat_l = rf + lev * (strat - rf)
    out["H1 B&H同リスク倍率"] = lev
    out["H1 同リスクCAGR%"] = cagr(strat_l) * 100
    out["B&H CAGR%"] = cagr(r) * 100
    # H2 Halloween: 年ごとの(11-4月平均 − 5-10月平均)の t
    y = pd.DataFrame({"ex": ex, "w": win})
    y["yr"] = np.where(r.index.month >= 11, r.index.year + 1, r.index.year)
    g = y.groupby(["yr", "w"]).ex.mean().unstack().dropna()
    out["H2 冬-夏 bp/日"] = (g[True] - g[False]).mean() * 1e4
    out["H2 t(年単位)"] = tstat(g[True] - g[False])
    # H3 祝日前
    out["H3 祝日前 bp"] = ex[pre].mean() * 1e4
    out["H3 t(差)"] = (ex[pre].mean() - ex[~pre].mean()) / np.sqrt(ex[pre].var() / max(pre.sum(), 1) + ex[~pre].var() / (~pre).sum())
    out["日数"] = len(r)
    return pd.Series(out, name=name)


def h123():
    us = ff("F-F_Research_Data_Factors_daily.csv")
    jp = ff("Japan_3_Factors_Daily.csv")
    spy = stock("SPY").pct_change().dropna()
    rf_spy = us.rf.reindex(spy.index).fillna(0)
    blocks = [
        calendar_block("米国 1926-2025（主）", us.ret, us.rf),
        calendar_block("米国 1926-1959", us.ret.loc[:"1959"], us.rf.loc[:"1959"]),
        calendar_block("米国 1960-1992", us.ret.loc["1960":"1992"], us.rf.loc["1960":"1992"]),
        calendar_block("米国 1993-2025", us.ret.loc["1993":], us.rf.loc["1993":]),
        calendar_block("米国 2010-2025", us.ret.loc["2010":], us.rf.loc["2010":]),
        calendar_block("日本 1990-2025(USD)", jp.ret, jp.rf),
        calendar_block("SPY実ETF 費用0.05%", spy, rf_spy, 0.0005),
    ]
    return pd.concat(blocks, axis=1).T


def h4():
    from lab.intraday_data import fetch
    rows = []
    for s in "SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split():
        d = fetch(s)
        d = d[(d.index.time >= time(9, 30)) & (d.index.time < time(16, 0))]
        dc = d.groupby(d.index.normalize()).close.last()
        prev = dc.shift()
        for day, g in d.groupby(d.index.normalize()):
            if len(g) < 78 or pd.isna(prev.get(day)):
                continue
            tm = np.array(g.index.time)
            c10 = g.close[tm < time(10, 0)].iloc[-1]
            e = g.open[tm >= time(15, 30)].iloc[0]
            x = g.close.iloc[-1]
            r1 = c10 / prev[day] - 1
            rows.append({"sym": s, "day": day, "sig": np.sign(r1), "last": x / e - 1})
    t = pd.DataFrame(rows)
    t["pnl"] = t.sig * t["last"] - 2 * 0.0002
    t["pnl0"] = t.sig * t["last"]
    return t.groupby("sym").apply(lambda g: pd.Series({
        "日数": len(g), "費用前bp": g.pnl0.mean() * 1e4, "t費用前": tstat(g.pnl0),
        "費用後bp": g.pnl.mean() * 1e4, "t費用後": tstat(g.pnl)}))


def h5():
    syms = "SPY EFA EEM TLT GLD SLV VNQ IWM".split()
    px = pd.concat({s: stock(s) for s in syms}, axis=1).loc["2004":]
    r = px.pct_change()
    me = px.resample("ME").last()
    mom = me / me.shift(12) - 1
    vol = r.rolling(60).std().resample("ME").last() * np.sqrt(252)
    w = np.sign(mom) * (0.10 / vol).clip(upper=1.0)
    w = w.div(w.notna().sum(axis=1), axis=0) * 1.0   # 銘柄数で割る（1資産あたり平等）
    w = w.fillna(0)
    lev = w.abs().sum(axis=1)
    w = w.div(np.maximum(lev / 2.0, 1), axis=0)       # 総建玉2倍まで
    wd = w.shift(1).reindex(r.index, method="ffill").fillna(0)
    turn = w.diff().abs().sum(axis=1).reindex(r.index).fillna(0)
    us = ff("F-F_Research_Data_Factors_daily.csv")
    rf = us.rf.reindex(r.index).fillna(0)
    strat = (wd * r.fillna(0)).sum(axis=1) + rf * (1 - wd.sum(axis=1)) - turn.shift(1).fillna(0) * 0.0005
    ew = r.mean(axis=1)
    spy = r["SPY"]
    st = strat.loc["2005":]
    res = {}
    for nm, a, b in (("全期間", "2005", END), ("前半", "2005", "2014"), ("後半", "2015", END)):
        s, e_, p = st.loc[a:b], ew.loc[a:b], spy.loc[a:b]
        f = rf.loc[a:b]
        res[nm] = {"TSMOM シャープ": sharpe(s, f), "均等B&H シャープ": sharpe(e_, f), "SPY シャープ": sharpe(p, f),
                   "TSMOM CAGR%": cagr(s) * 100, "SPY CAGR%": cagr(p) * 100,
                   "TSMOM 最大DD%": ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min() * 100,
                   "SPY 最大DD%": ((1 + p).cumprod() / (1 + p).cumprod().cummax() - 1).min() * 100,
                   "SPYとの相関": s.corr(p),
                   "50/50(SPY+TSMOM) シャープ": sharpe(0.5 * p + 0.5 * s, f)}
    return pd.DataFrame(res)


def h6():
    out = {}
    best = None
    for pair in ("btc_jpy", "eth_jpy", "xrp_jpy"):
        d = pd.read_csv(D / f"{pair}_4hour.csv", parse_dates=["time"]).set_index("time")
        d = d.loc["2017-06":END]
        r = d.close / d.open - 1
        slot = r.index.hour
        a, b = r.loc[:"2021-06"], r.loc["2021-07":]
        ma = a.groupby(a.index.hour).mean() * 1e4
        if pair == "btc_jpy":
            best = int(ma.idxmax())
        bb = b[b.index.hour == best]
        out[pair] = {"前半で最良の枠(UTC時)": best, "前半 bp": ma[best],
                     "後半 bp": bb.mean() * 1e4, "後半 t": tstat(bb),
                     "後半 他の枠 bp": b[b.index.hour != best].mean() * 1e4,
                     "後半 費用込み bp(taker往復0.3%)": bb.mean() * 1e4 - 30}
    return pd.DataFrame(out)


if __name__ == "__main__":
    print("== H1-H3 カレンダー ==")
    print(h123().round(2).to_string())
    print("\n== H5 資産分散TSMOM ==")
    print(h5().round(2).to_string())
    print("\n== H6 BTC 時間帯 ==")
    print(h6().round(2).to_string())
    print("\n== H4 日中モメンタム（前日終値→10:00 の向きで 15:30〜引け） ==")
    print(h4().round(2).to_string())
