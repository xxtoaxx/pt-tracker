"""前日の米国セクターの強弱 → 日本の同じ業種の値動き（公式データの終値ベース）.

日本: TOPIX-17業種ETF（野村 NAV、分配金再投資）。米国: SPDR セクターETF（SSGA NAV、トータルリターン）。
どちらも市場全体（TOPIX=1306 / SPY）を引いた「業種の相対リターン」で見る。
日本の営業日 d に対して、米国は「d より前の最後の米国営業日」（日本の朝に終わったセッション）。
検証:
  ① 当日: 日本 d の終値ベース相対リターン（前日終値→当日終値。寄りの窓を含む）と米国前日の相関
  ② 翌日: 日本 d+1（d の終値→d+1 の終値）と、同じ米国前日の相関 ＝ 日本の引けで乗って取れる残り
  ③ 売買: d の引けで米国前日の上位3業種を買い、下位3業種を売り、d+1 の引けで手仕舞い（片道0.1%）
期間 2009〜2025年（2026年は使わない）。
"""
import numpy as np
import pandas as pd
import dashboard.official_data as od
from dashboard.official_data import load

_g = od._get
od._get = lambda url, name, max_age=86400, referer=None: _g(url, name, 10**9, referer)  # 研究用: キャッシュを使う

MAP = {"1617.T": "XLP", "1618.T": "XLE", "1619.T": "XLB", "1620.T": "XLB", "1621.T": "XLV",
       "1622.T": "XLY", "1623.T": "XLB", "1624.T": "XLI", "1625.T": "XLK", "1626.T": "XLC",
       "1627.T": "XLU", "1628.T": "XLI", "1629.T": "XLI", "1630.T": "XLY", "1631.T": "XLF",
       "1632.T": "XLF", "1633.T": "XLRE"}
COST = 0.001


def main():
    jp, fj = load("jp", list(MAP) + ["1306.T"])
    us, fu = load("us", sorted(set(MAP.values())) + ["SPY"])
    jp, us = jp.loc[:"2025-12-31"], us.loc[:"2025-12-31"]
    rj = jp.pct_change()
    rj = rj.sub(rj["1306.T"], axis=0).drop(columns="1306.T")
    ru = us.pct_change()
    ru = ru.sub(ru["SPY"], axis=0).drop(columns="SPY")
    # 日本の日 d → 直前の米国営業日
    idx = pd.DataFrame({"d": rj.index})
    usd = pd.DataFrame({"u": ru.index})
    m = pd.merge_asof(idx, usd, left_on="d", right_on="u", allow_exact_matches=False)
    usprev = ru.reindex(m.u.values)
    usprev.index = rj.index
    X = pd.DataFrame({j: usprev[u] for j, u in MAP.items() if j in rj and u in usprev})
    Y0 = rj[X.columns]
    Y1 = Y0.shift(-1)
    ok = X.notna().sum(axis=1) >= 10
    X, Y0, Y1 = X[ok], Y0[ok], Y1[ok]

    def pooled(Y):
        a = pd.concat([X.stack(), Y.stack()], axis=1).dropna()
        return a.corr().iloc[0, 1], len(a)

    c0, n0 = pooled(Y0)
    c1, n1 = pooled(Y1)
    # 日ごとの順位相関（業種間で米国の強弱順と日本の強弱順が一致するか）
    ic0 = X.rank(axis=1).corrwith(Y0.rank(axis=1), axis=1).dropna()
    ic1 = X.rank(axis=1).corrwith(Y1.rank(axis=1), axis=1).dropna()
    tt = lambda s: s.mean() / s.std() * np.sqrt(len(s))
    print(f"期間 {X.index[0].date()}〜{X.index[-1].date()}  日数 {len(X)}  欠損: {fj or '-'} {fu or '-'}")
    print(f"① 当日（窓込み）: 相関 {c0:.3f}  日次順位相関 平均 {ic0.mean():.3f} (t={tt(ic0):.1f})")
    print(f"② 翌日（日本の引けで乗った残り）: 相関 {c1:.3f}  日次順位相関 平均 {ic1.mean():.3f} (t={tt(ic1):.1f})")

    # ③ 売買
    rk = X.rank(axis=1)
    n = X.notna().sum(axis=1)
    longm = rk.ge(n - 2, axis=0)
    shortm = rk.le(3, axis=0)
    gross = (Y1[longm].mean(axis=1) - Y1[shortm].mean(axis=1)).dropna()
    hold_l = longm.astype(int).diff().abs().sum(axis=1) / 3
    hold_s = shortm.astype(int).diff().abs().sum(axis=1) / 3
    turn = ((hold_l + hold_s) / 2).reindex(gross.index).fillna(1)
    net = gross - turn * 2 * COST
    for name, s in (("費用前", gross), ("費用後(片道0.1%)", net)):
        print(f"③ 上位3買い・下位3売り 翌日引けまで {name}: 1日平均 {s.mean()*1e4:.1f}bp  t={tt(s):.2f}  年率 {s.mean()*252*100:.1f}%")
    print(f"   1日あたりの入れ替え率 {turn.mean():.2f}")
    # 米国の動きが大きかった日（上位業種の相対リターンが+1%超）
    big = X.max(axis=1) > 0.01
    print(f"④ 米国で業種差が大きい日だけ（{big.sum()}日）: ①当日 順位相関 {ic0[big[big].index.intersection(ic0.index)].mean():.3f}  "
          f"②翌日 {ic1[big[big].index.intersection(ic1.index)].mean():.3f}")
    yrs = net.groupby(net.index.year).sum() * 100
    print("   年別(費用後 %):", " ".join(f"{y}:{v:+.0f}" for y, v in yrs.items()))


if __name__ == "__main__":
    main()
