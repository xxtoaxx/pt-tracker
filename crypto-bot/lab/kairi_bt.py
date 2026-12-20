"""乖離リバウンド（kairi.html のルール）の過去検証。J-Quants 日足 2024-09〜2026-09、TOPIX500 は時点の規模区分。
買い: 終値の25日線乖離 −15/−20/−25/−30% で 合計1/2/3/4単位（1単位=資産の2.5%、全体40単位まで、深い順）。翌寄成。
売り(終値判定→翌寄成): ①乖離≤−50% 全部 ②20日目 全部 ③25日線超え 全部 ④−5%超え 半分 ⑤半分後に終値<建値 残り ⑥半分から5日 残り
手数料0。分割調整済み価格。"""
import numpy as np, pandas as pd, json, sys
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
df = pd.concat((pd.read_csv(f, usecols=["Date", "Code", "AdjO", "AdjC"], dtype={"Code": str}) for f in sorted((D / "all").glob("*.csv"))))
df["Date"] = pd.to_datetime(df.Date)
O = df.pivot(index="Date", columns="Code", values="AdjO")
C = df.pivot(index="Date", columns="Code", values="AdjC")
m = pd.read_csv(D / "master.csv", dtype={"Code": str})
T5 = {"TOPIX Core30", "TOPIX Large70", "TOPIX Mid400"}
u1 = set(m[(m["asof"] == "2024-09-30") & m.ScaleCat.isin(T5)].Code)
u2 = set(m[(m["asof"] == "2025-10-31") & m.ScaleCat.isin(T5)].Code)
sma = C.rolling(25).mean()
dev = C / sma - 1
dates = C.index
UNIT, MAXU, CAP0 = 0.025, 40, 10_000_000
cash, pos, trades, eq = CAP0, {}, [], []
pending = []  # (code, action, qty_or_units)


def tier(d):
    return 4 if d <= -.30 else 3 if d <= -.25 else 2 if d <= -.20 else 1 if d <= -.15 else 0


for i, t in enumerate(dates):
    # 1) 寄りで前日の注文を執行
    for code, act, arg in pending:
        op = O.at[t, code] if code in O.columns else np.nan
        if np.isnan(op):
            continue
        if act == "sell":
            p = pos.get(code)
            if not p:
                continue
            q = p["q"] if arg == "all" else p["q"] // 2
            if q <= 0:
                continue
            cash += q * op
            trades.append(dict(code=code, side="sell", date=t, px=op, q=q, cost=p["cost"], why=p.get("why_sell", "")))
            p["q"] -= q
            p["realized"] += q * (op - p["cost"])
            if p["q"] == 0:
                trades[-1]["close"] = True
                trades[-1]["ret"] = p["realized"] / p["invested"]
                trades[-1]["days"] = p["days"]
                trades[-1]["entry"] = p["entry"]
                del pos[code]
            else:
                p["half"] = 0
        else:  # buy units
            equity = cash + sum(pp["q"] * C.iloc[i - 1][c] for c, pp in pos.items())
            amt = equity * UNIT * arg
            q = int(amt // op)
            if q <= 0 or q * op > cash:
                continue
            cash -= q * op
            p = pos.setdefault(code, dict(q=0, cost=0.0, units=0, days=0, half=None, entry=t, invested=0.0, realized=0.0))
            p["cost"] = (p["cost"] * p["q"] + op * q) / (p["q"] + q)
            p["q"] += q; p["units"] += arg; p["invested"] += q * op
            trades.append(dict(code=code, side="buy", date=t, px=op, q=q, units=arg))
    pending = []
    # 2) 終値で評価
    for c, p in pos.items():
        p["days"] += 1
        if p["half"] is not None:
            p["half"] += 1
    equity = cash + sum(p["q"] * C.at[t, c] for c, p in pos.items() if not np.isnan(C.at[t, c]))
    eq.append((t, equity, sum(p["units"] for p in pos.values())))
    if i == len(dates) - 1:
        break
    univ = u1 if t < pd.Timestamp("2025-10-31") else u2
    dv = dev.loc[t]
    for c, p in pos.items():
        d, cl = dv.get(c, np.nan), C.at[t, c]
        if np.isnan(d):
            continue
        why = None
        if d <= -.50: why, a = "乖離−50%", "all"
        elif p["days"] >= 20: why, a = "20日目", "all"
        elif d > 0: why, a = "25日線超え", "all"
        elif p["half"] is None and d > -.05: why, a = "−5%超え半分", "half"
        elif p["half"] is not None and cl < p["cost"]: why, a = "半分後 建値割れ", "all"
        elif p["half"] is not None and p["half"] >= 5: why, a = "半分から5日", "all"
        if why:
            p["why_sell"] = why
            pending.append((c, "sell", a))
    selling = {c for c, a, _ in pending}
    used = sum(p["units"] for c, p in pos.items() if c not in selling)
    cand = []
    for c in univ:
        d = dv.get(c, np.nan)
        if np.isnan(d) or c in selling:
            continue
        need = tier(d) - (pos[c]["units"] if c in pos else 0)
        if need > 0 and (c not in pos or pos[c]["half"] is None):
            cand.append((d, c, need))
    for d, c, need in sorted(cand):
        need = min(need, MAXU - used)
        if need <= 0:
            break
        pending.append((c, "buy", need)); used += need

E = pd.DataFrame(eq, columns=["date", "equity", "units"]).set_index("date")
tr = pd.DataFrame(trades)
closed = tr[tr.get("close", False) == True] if "close" in tr else tr.iloc[0:0]
t1306 = pd.read_csv(D / "13060.csv", parse_dates=["Date"]).set_index("Date").AdjC.reindex(E.index)
r = E.equity.pct_change().dropna()
yrs = len(r) / 245
st = dict(start=str(E.index[0].date()), end=str(E.index[-1].date()), final=round(E.equity.iloc[-1]),
          ret=round((E.equity.iloc[-1] / CAP0 - 1) * 100, 1), cagr=round(((E.equity.iloc[-1] / CAP0) ** (1 / yrs) - 1) * 100, 1),
          mdd=round((E.equity / E.equity.cummax() - 1).min() * 100, 1), sharpe=round(r.mean() / r.std() * np.sqrt(245), 2),
          topix=round((t1306.iloc[-1] / t1306.iloc[0] - 1) * 100, 1),
          topix_mdd=round((t1306 / t1306.cummax() - 1).min() * 100, 1),
          n=len(closed), win=round((closed.ret > 0).mean() * 100, 1) if len(closed) else 0,
          avg=round(closed.ret.mean() * 100, 2) if len(closed) else 0, med=round(closed.ret.median() * 100, 2) if len(closed) else 0,
          best=round(closed.ret.max() * 100, 1) if len(closed) else 0, worst=round(closed.ret.min() * 100, 1) if len(closed) else 0,
          days=round(closed.days.mean(), 1) if len(closed) else 0, exposure=round(E.units.mean() / MAXU * 100, 1))
print(json.dumps(st, ensure_ascii=False, indent=1))
print("売り理由:", tr[tr.side == "sell"].why.value_counts().to_dict())
E["topix"] = t1306 / t1306.iloc[0] * CAP0
E.to_csv(D / "kairi_equity.csv")
closed.to_csv(D / "kairi_trades.csv", index=False)
json.dump(st, open(D / "kairi_stats.json", "w"), ensure_ascii=False)
