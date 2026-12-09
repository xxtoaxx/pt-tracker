import numpy as np
import pandas as pd
import pytest

from bot import backtest as bt
from bot import paper
from bot.strategies import registry
from bot.validate import windows


def make_df(n=600, seed=1):
    rng = np.random.default_rng(seed)
    close = 1e6 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": 1.0}, index=idx)


@pytest.mark.parametrize("spec", registry(), ids=lambda s: s.name)
def test_no_lookahead(spec):
    """足 t までのデータが同じなら、t 以降をどう書き換えても pos[t] は変わらない。"""
    df = make_df()
    t = 400
    p = spec.params()[0]
    a = spec.fn(df, **p).astype(float)
    df2 = df.copy()
    df2.iloc[t + 1:, :4] *= 3.0  # 未来だけ改変
    b = spec.fn(df2, **p).astype(float)
    np.testing.assert_allclose(a.iloc[: t + 1].fillna(-1), b.iloc[: t + 1].fillna(-1))


def test_positions_in_range():
    df = make_df()
    for spec in registry():
        for p in spec.params()[:3]:
            pos = spec.fn(df, **p).astype(float).fillna(0)
            assert pos.between(0, 1).all(), spec.name


def test_buy_hold_matches_price_minus_entry_cost():
    df = make_df()
    fee, slip = 0.001, 0.0005
    res = bt.run(df, pd.Series(1.0, index=df.index), fee, slip)
    # 初回の足でコスト控除、その後は価格に完全連動
    expected = (1 - (fee + slip)) * df["close"].iloc[-1] / df["close"].iloc[0]
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_position_applies_next_bar():
    df = make_df(10)
    pos = pd.Series(0.0, index=df.index)
    pos.iloc[5] = 1.0  # 足5の確定時に買い、足6で手仕舞い
    res = bt.run(df, pos, 0.0, 0.0)
    r = df["close"].pct_change()
    assert res.returns.iloc[5] == 0.0
    assert res.returns.iloc[6] == pytest.approx(r.iloc[6])
    assert res.returns.iloc[7] == 0.0


def test_cost_proportional_to_turnover():
    df = make_df(10)
    pos = pd.Series([0, 1, 0, 0.5, 0.5, 0, 0, 0, 0, 0], index=df.index, dtype=float)
    res = bt.run(df, pos, 0.01, 0.0)
    assert res.fees == pytest.approx((1 + 1 + 0.5 + 0.5) * 0.01)


def test_dca_invests_everything():
    df = make_df(70)
    res = bt.run_dca(df, 7, 0.0, 0.0)
    assert res.turnover.sum() == pytest.approx(1.0)


def test_walkforward_windows_disjoint():
    idx = pd.date_range("2017-01-01", "2024-01-01", freq="D", tz="UTC")
    ws = list(windows(idx, 2, 6))
    for (tr0, te0, te1), nxt in zip(ws, ws[1:]):
        assert tr0 < te0 < te1
        assert te1 == nxt[1]  # テスト区間は連続・非重複
    assert ws[0][1] == idx[0] + pd.DateOffset(years=2)


def test_paper_rebalance(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "STATE_ROOT", tmp_path)
    acct = paper.PaperAccount("t", 1_000_000)
    t = acct.rebalance(0.5, bid=99.0, ask=101.0, mid=100.0, fee=0.001,
                       min_change=0.05, min_order_coin=0.0)
    assert t["side"] == "buy"
    assert acct.s["jpy"] == pytest.approx(500_000)
    assert acct.s["coin"] == pytest.approx(500_000 * 0.999 / 101)
    # 差が閾値未満なら売買しない
    assert acct.rebalance(0.52, 99, 101, 100, 0.001, 0.05, 0.0) is None
    t = acct.rebalance(0.0, 99, 101, 100, 0.001, 0.05, 0.0)
    assert t["side"] == "sell" and acct.s["coin"] == 0
    assert (tmp_path / "t" / "trades.csv").exists()


# ---------------- ema_touch ----------------
from bot import ema_touch as et


def _bars(rows):
    idx = pd.date_range("2025-01-01", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_ema_touch_signals_no_lookahead():
    df = make_df(800)
    t = 600
    a = et.signals(df, 20, "any4")
    df2 = df.copy()
    df2.iloc[t + 1:, :4] *= 0.5
    b = et.signals(df2, 20, "any4")
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x[: t + 1], y[: t + 1])


def test_pinbar_and_engulfing_shapes():
    df = _bars([[100, 101, 99, 99.5],     # 陰線
                [99.4, 100.1, 95, 100],    # 下ヒゲ長いピンバー（陽線）
                [101, 101.5, 98, 98.5],    # 陰線
                [98.4, 102, 98, 101.5]])   # 陽線包み足
    assert et.pattern_mask(df, "pinbar", "long").tolist() == [False, True, False, False]
    assert et.pattern_mask(df, "engulfing", "long").tolist()[3]
    # ショート用は反転: 上ヒゲの長い足をピンバーと判定
    df_s = _bars([[100, 105, 99.9, 100.6]])
    assert et.pattern_mask(df_s, "pinbar", "short").iloc[0]


def test_stop_checked_before_target_same_bar():
    # 手動でトレードを作る: エントリー後の足が SL と TP の両方に届く → 損切り扱い
    rows = [[100, 100, 100, 100]] * 30
    df = _bars(rows)
    p = et.Params(pattern="none", swing=5, exit="rr1", fee=0, slip=0)
    ls = np.zeros(len(df), bool); ls[10] = True
    df.iloc[6, df.columns.get_loc("low")] = 98      # 直近安値 = SL 98
    df.iloc[12, [0, 1, 2, 3]] = [100, 103, 97, 100]  # 同一足で TP(102) と SL(98) に到達
    orig = et.signals
    et.signals = lambda *a, **k: (ls.copy(), np.zeros(len(df), bool))
    try:
        t = et.backtest(df, p)
    finally:
        et.signals = orig
    assert len(t) == 1 and t["reason"].iloc[0] == "stop"
    assert t["r_gross"].iloc[0] == pytest.approx(-1.0)


# ---------------- mtf_dow ----------------
from bot import mtf_dow as md


def _df15(n=6000, seed=3):
    rng = np.random.default_rng(seed)
    close = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    o = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, close) * 1.001,
                         "low": np.minimum(o, close) * 0.999, "close": close,
                         "volume": 1.0}, index=idx)


def test_mtf_build_no_lookahead():
    df = _df15()
    t = 4000
    a = md.build(df, md.Params())
    df2 = df.copy()
    df2.iloc[t + 1:, :4] *= 1.5
    b = md.build(df2, md.Params())
    pd.testing.assert_frame_equal(a.iloc[: t + 1], b.iloc[: t + 1])


def test_mtf_backtest_runs():
    t = md.backtest(_df15(), md.Params(fee=0, slip=0))
    assert len(t) > 0 and (t["risk_pct"] > 0).all()


# ---------------- candle_lab ----------------
from bot import candle_lab as cl


def _ohlc(rows):
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_phb_1bar_fills_at_prev_high_or_gap_open():
    df = _ohlc([[100, 101, 99, 100],
                [100, 103, 99.5, 102],    # 前足高値101を上抜け → 101で約定、終値102
                [105, 106, 104, 104.5]])  # 窓開けで103超え → 始値105で約定
    r, held, tr = cl.simulate(df, "phb_1bar", "D", False, 0.0)
    assert tr[0] == pytest.approx(102 / 101 - 1)
    assert tr[1] == pytest.approx(104.5 / 105 - 1)


def test_phb_trail_exits_at_prev_low():
    df = _ohlc([[100, 101, 99, 100],
                [100, 102, 99.5, 101.5],   # 101で買い
                [101.5, 103, 100.5, 102.5],
                [102, 102.2, 99, 99.5]])   # 前足安値100.5割れ → 100.5で手仕舞い
    r, held, tr = cl.simulate(df, "phb_trail", "D", False, 0.0)
    assert len(tr) == 1 and tr[0] == pytest.approx(100.5 / 101 - 1)
    eq = np.prod(1 + r[1:])
    assert eq == pytest.approx(100.5 / 101)


def test_bh_equals_price_ratio():
    df = _ohlc([[100, 101, 99, 100], [100, 102, 99, 110], [110, 111, 100, 105]])
    r, held, tr = cl.simulate(df, "BH", "D", False, 0.0)
    assert np.prod(1 + r[1:]) == pytest.approx(1.05)


# ---------------- sector_mom ----------------
from bot import sector_mom as sm


def _sector_px(n_months=30):
    idx = pd.bdate_range("2020-01-01", periods=n_months * 21)
    syms = list(sm.SECTORS) + [sm.BENCH]
    # 業種ごとに一定の上昇率（XLK が最強、XLU が最弱）
    drift = {s: 0.0002 * i for i, s in enumerate(reversed(syms))}
    drift["XLK"] = 0.003
    return pd.DataFrame({s: 100 * np.exp(np.arange(len(idx)) * drift[s]) for s in syms}, index=idx)


def test_sector_ranking_top_is_strongest():
    asof, df = sm.ranking(_sector_px(), top=3)
    assert df.index[0] == "XLK"
    assert (df["判定"] == "買い").sum() == 3
    assert df["12-1ヶ月"].is_monotonic_decreasing


def test_sector_momentum_skips_last_month():
    pm = _sector_px().resample("ME").last()
    mom = sm.momentum(pm)
    i = len(pm) - 1
    assert mom.iloc[i]["XLK"] == pytest.approx(pm.iloc[i - 1]["XLK"] / pm.iloc[i - 12]["XLK"] - 1)


def test_sector_backtest_holds_top_only():
    bt = sm.backtest(_sector_px(), top=2)
    assert len(bt) > 0
    assert all(p.split(",")[0] == "XLK" for p in bt.picks)


# ---- dashboard sector card
from dashboard import sector_card as sc


def _synthetic_daily(syms, days=800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=days)
    drift = np.linspace(-0.0005, 0.001, len(syms))
    return pd.DataFrame({s: 100 * np.exp(np.cumsum(drift[i] + 0.01 * rng.standard_normal(days)))
                         for i, s in enumerate(syms)}, index=idx)


def test_sector_card_excludes_current_month_and_ranks():
    reg = sc.REGIONS["us"]
    d = _synthetic_daily(list(reg.sectors) + [reg.bench])
    today = (d.index[-1] - pd.Timedelta(days=5)).date()  # 当月途中
    pm = sc.month_end(d[d.index <= pd.Timestamp(today)], today)
    assert pm.index[-1].to_period("M") < pd.Timestamp(today).to_period("M")
    asof, df, bm = sc.rank(pm, reg)
    assert list(df["rank"]) == list(range(1, len(df) + 1))
    assert df["m121"].is_monotonic_decreasing
    exp = pm.iloc[-2] / pm.iloc[-13] - 1
    assert df["m121"].iloc[0] == pytest.approx(exp[reg.sectors.keys()].max())
    assert df["top"].sum() == 3


def test_sector_card_inject_is_idempotent():
    page = ("<main><section class='card wide sc' data-card='1'>JP</section><section>x</section>"
            "<section class='card wide sc' data-card='2'>US</section></main>")
    out = page
    for _ in range(2):
        for k, reg in sc.REGIONS.items():
            d = _synthetic_daily(list(reg.sectors) + [reg.bench], seed=1)
            out = sc.inject(out, reg, sc.build(d, reg, today=dt.date(2026, 12, 9)))
    assert out.count("<!--secmom-jp-->") == 1 and out.count("<!--secmom-us-->") == 1
    assert out.index("data-card='1'") < out.index("secmom-jp") < out.index("data-card='2'")
    assert out.index("data-card='2'") < out.index("secmom-us")


import datetime as dt  # noqa: E402
