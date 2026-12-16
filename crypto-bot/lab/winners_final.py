"""H1 RSI2 ETF の2026年最終検証（1回のみ）。ルール・ETF・コストは lab/winners.py と同一。シグナル計算用に2025以前も読む."""
import numpy as np, pandas as pd
import lab.winners as w
w.END = "2026-12-31"
w.load = lambda s: pd.read_csv(w.D / "stocks" / f"{s}.csv", parse_dates=["date"]).set_index("date")
rows = []
for s in w.ETF:
    x = w.load(s)
    mu = x.close.loc[:"2025"].pct_change().mean()
    for d, r, h in w.h1(x):
        if d.year == 2026:
            rows.append((s, d, r, r - mu * h - w.COST, h))
t = pd.DataFrame(rows, columns=["sym", "date", "raw", "ex", "hold"])
wk = t.groupby(t.date.dt.to_period("W")).ex.mean()
print("回数", len(t), "平均超過bp", round(t.ex.mean() * 1e4, 1), "勝率%", round((t.raw - w.COST > 0).mean() * 100, 1),
      "週クラスタt", round(wk.mean() / wk.std() * np.sqrt(len(wk)), 2), "週数", len(wk))
print(t.groupby("sym").ex.mean().mul(1e4).round(0).to_dict())
