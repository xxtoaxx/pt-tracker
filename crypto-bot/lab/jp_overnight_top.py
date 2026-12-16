"""【注意】初回結果(平均36bp, t4.1)は前日ストップ高張り付き引け(引成で約定不可)が主因と判明 → stuck除外を追加。
X2 実用版（全データ取得後に1回実行、事前登録 2026-12-17）:
流動性 20日平均売買代金≥5億円・株価≥100円。前日までの20日累積夜間リターン上位20銘柄を引成で買い翌寄成で売る。等ウェイト、手数料0。
比較: 同ユニバース全体の夜間、TOPIX ETF 1306 の夜間/B&H。"""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "jq"
df = pd.concat((pd.read_csv(f, usecols=["Date", "Code", "AdjO", "AdjC", "C", "H", "UL", "Va"], dtype={"Code": str}) for f in sorted((D / "all").glob("*.csv"))))
df["Date"] = pd.to_datetime(df.Date)
num = pd.to_numeric(df.Code.str[:4], errors="coerce")
df = df[~(num.between(1305, 1699) | num.between(2510, 2899))]
O, C, P, VA, H, UL = (df.pivot(index="Date", columns="Code", values=v) for v in ("AdjO", "AdjC", "C", "Va", "H", "UL"))
stuck = ((UL == 1) & (P >= H)).shift(1).fillna(False).astype(bool)
on = (O / C.shift(1) - 1).where(lambda v: v.abs() < 0.5)
elig = ((VA.rolling(20).mean() >= 5e8) & (P >= 100)).shift(1).fillna(False).astype(bool)
past = np.log1p(on).rolling(20, min_periods=15).sum().shift(1).where(elig)
rank = past.rank(axis=1, ascending=False)
pick = (rank <= 20) & ~stuck
idx = on.index
ex = idx.month.isin([3, 6, 9, 12]) & (idx.day >= 26)
port = on.where(pick).mean(axis=1)[~ex].iloc[21:]
mkt = on.where(elig).mean(axis=1)[~ex].reindex(port.index)
e = (O / C.shift(1) - 1)["13060"] if "13060" in O else None
t = pd.read_csv(D / "13060.csv", parse_dates=["Date"]).set_index("Date")
topon = (t.AdjO / t.AdjC.shift(1) - 1).reindex(port.index)
turn = pick.astype(int).diff().abs().sum(axis=1).reindex(port.index).mean() / 2
def st(s, nm):
    s = s.dropna(); w = (1 + s).cumprod()
    print(f"{nm}: 平均 {s.mean()*1e4:.1f}bp t {s.mean()/s.std()*np.sqrt(len(s)):.2f} 累計 {(w.iloc[-1]-1)*100:.1f}% SR {s.mean()/s.std()*np.sqrt(245):.2f} 最大下落 {(w/w.cummax()-1).min()*100:.1f}%"
          f" | 前半 {s[s.index<'2025-09-01'].mean()*1e4:.1f}bp 後半 {s[s.index>='2025-09-01'].mean()*1e4:.1f}bp")
print(f"期間 {port.index[0]:%Y-%m-%d}〜{port.index[-1]:%Y-%m-%d} 日数 {len(port)} 1日の入替 {turn:.1f}銘柄")
st(port, "上位20 夜間")
st(mkt, "ユニバース平均 夜間")
st(port - mkt, "超過")
st(topon, "TOPIX1306 夜間")
m = pd.DataFrame({"上位20": port, "市場": mkt}).resample("ME").apply(lambda v: (1 + v).prod() - 1) * 100
print(m.round(1).T.to_string())
