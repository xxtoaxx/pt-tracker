"""Zarattini-Aziz-Barbon (2024) 型 日中モメンタム「ノイズ領域」の再現（SPY/QQQ 5分足 2023-2025、Tiingo IEX）。
σ_t = 過去14日の |その時刻の価格/始値 − 1| の平均。上限 = max(始値, 前日終値)×(1+σ_t)、下限 = min(...)×(1−σ_t)。
10:00から30分ごとに判定: 上限超えでロング、下限割れでショート。保有中はトレーリング（ロング: max(上限, VWAP) 割れで手仕舞い、ショートは逆）。15:55で全決済。
ポジションは1倍（レバなし）、コスト片道1bp。論文標本は〜2024-02 → 2024-03以降が公表後。"""
import numpy as np, pandas as pd, glob, sys
COST = 1e-4
def load(sym):
    fs = sorted(glob.glob(f"data/intraday/{sym}_*.csv"))
    x = pd.concat(pd.read_csv(f, parse_dates=["date"]) for f in fs).drop_duplicates("date").set_index("date").sort_index()
    x.index = x.index.tz_convert("America/New_York") if x.index.tz is not None else x.index
    return x
def run(sym):
    x = load(sym)
    x["d"] = x.index.date
    x["tm"] = x.index.strftime("%H:%M")
    days = sorted(x.d.unique())
    piv = x.pivot_table(index="d", columns="tm", values="close")
    op = x.groupby("d").open.first()
    mv = (piv.div(op, axis=0) - 1).abs()
    sig = mv.rolling(14).mean().shift(1)
    prevc = x.groupby("d").close.last().shift(1)
    out = []
    for d in days:
        g = x[x.d == d]
        if len(g) < 70 or np.isnan(prevc.get(d, np.nan)) or d not in sig.index or sig.loc[d].isna().all():
            continue
        o = g.open.iloc[0]; ub0, lb0 = max(o, prevc[d]), min(o, prevc[d])
        tp = (g.high + g.low + g.close) / 3
        vwap = (tp * g.volume).cumsum() / g.volume.cumsum().replace(0, np.nan)
        pos, entry, pnl = 0, None, 0.0
        for ts, r in g.iterrows():
            tm = r.tm
            if tm >= "15:55":
                break
            if tm[3:] in ("00", "30") and tm >= "10:00" or (pos != 0):
                s = sig.loc[d].get(tm, np.nan)
                if np.isnan(s):
                    continue
                ub, lb, px = ub0 * (1 + s), lb0 * (1 - s), r.close
                vw = vwap.loc[ts]
                if pos == 1 and px < max(ub, vw) and tm[3:] in ("00", "30"):
                    pnl += px / entry - 1 - COST; pos = 0
                elif pos == -1 and px > min(lb, vw) and tm[3:] in ("00", "30"):
                    pnl += entry / px - 1 - COST; pos = 0
                if pos == 0 and tm[3:] in ("00", "30") and tm >= "10:00":
                    if px > ub: pos, entry = 1, px; pnl -= COST
                    elif px < lb: pos, entry = -1, px; pnl -= COST
        last = g[g.tm < "16:00"].close.iloc[-1]
        if pos == 1: pnl += last / entry - 1 - COST
        if pos == -1: pnl += entry / last - 1 - COST
        out.append((pd.Timestamp(d), pnl))
    return pd.Series(dict(out))
for sym in ("SPY", "QQQ"):
    r = run(sym)
    bh = load(sym).close.resample("D").last().dropna().pct_change()
    for nm, m in (("2023", r.index.year == 2023), ("2024-01〜02（論文標本内）", (r.index < "2024-03-01") & (r.index.year == 2024)), ("2024-03〜2025（公表後）", r.index >= "2024-03-01"), ("全期間", r.index.year > 0)):
        s = r[m]
        print(f"{sym} {nm}: 日数{len(s)} 累計 {((1+s).prod()-1)*100:+.1f}% 平均 {s.mean()*1e4:+.1f}bp t {s.mean()/s.std()*np.sqrt(len(s)):+.2f} SR {s.mean()/s.std()*np.sqrt(252):.2f} 取引日率 {(s!=0).mean()*100:.0f}%")
    b = bh.loc[str(r.index[0].date()):]
    print(f"  参考 {sym} ただ持つ SR {b.mean()/b.std()*np.sqrt(252):.2f} 相関 {r.corr(b.reindex(r.index)):.2f}")
