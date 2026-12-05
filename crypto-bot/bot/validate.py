"""取引スタイルの比較検証（ウォークフォワード）。

手順:
  1. 各戦略 × 各パラメータで全期間のポジション系列を計算（指標は過去データのみ使用）。
  2. ローリング窓: 学習 train_years 年でシャープ最大のパラメータを選び、
     直後 test_months ヶ月にだけ適用。窓をずらして繰り返し、テスト区間をつなげる。
  3. つなげたポジション系列を、コスト込みでもう一度バックテスト（= アウトオブサンプル成績）。
     パラメータ切替時の売買コストも含まれる。
  4. 比較: ガチホ・積立(DCA) と同一期間で比較。

使い方:
  python -m bot.validate --timeframes 1day 4hour
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data
from .strategies import registry

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
TF_SCALE = {"1day": 1.0, "12hour": 2.0, "8hour": 3.0, "4hour": 6.0, "1hour": 24.0}


def _sharpe(r: pd.Series, bpy: int) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(bpy)) if sd > 0 else -np.inf


def sharpe_ci(sr: float, years: float) -> tuple[float, float]:
    """年率シャープの近似95%信頼区間（Lo 2002, iid 仮定）。"""
    se = np.sqrt((1 + 0.5 * sr ** 2) / years)
    return sr - 1.96 * se, sr + 1.96 * se


def sharpe_diff_bootstrap(a: pd.Series, b: pd.Series, bpy: int, block: int = 30,
                          n_boot: int = 2000, seed: int = 0) -> float:
    """ブロック・ブートストラップで P(Sharpe(a) - Sharpe(b) <= 0) を推定。

    自己相関を残すため連続 block 本ずつ再標本化する。小さいほど a が b より優位。
    """
    X = np.column_stack([a.to_numpy(), b.to_numpy()])
    n = len(X)
    if n < block * 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    nb = n // block
    k = np.sqrt(bpy)
    cnt = 0
    for _ in range(n_boot):
        idx = (rng.integers(0, n - block, nb)[:, None] + np.arange(block)).ravel()
        x = X[idx]
        sd = x.std(axis=0, ddof=1)
        sr = np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1) * k, 0.0)
        cnt += sr[0] - sr[1] <= 0
    return cnt / n_boot


def windows(index: pd.DatetimeIndex, train_years: float, test_months: int):
    start = index[0]
    t0 = start + pd.DateOffset(months=int(train_years * 12))
    while t0 < index[-1]:
        t1 = min(t0 + pd.DateOffset(months=test_months), index[-1] + pd.Timedelta(seconds=1))
        yield (t0 - pd.DateOffset(months=int(train_years * 12)), t0, t1)
        t0 = t1


def evaluate_timeframe(tf: str, pair: str, start: str, train_years: float,
                       test_months: int, fee: float, slip: float) -> dict:
    df = data.load(pair, tf, start=start)
    bpy = data.BARS_PER_YEAR[tf]
    specs = registry(bpy, TF_SCALE[tf])
    wins = list(windows(df.index, train_years, test_months))
    oos_start = wins[0][1]
    oos_mask = df.index >= oos_start
    df_oos = df[oos_mask]
    years_oos = len(df_oos) / bpy

    rows, equities, choices = [], {}, {}
    for spec in specs:
        params = spec.params()
        pos_by_p, ret_by_p = [], []
        for p in params:
            pos = spec.fn(df, **p).astype(float)
            pos_by_p.append(pos)
            ret_by_p.append(bt.run(df, pos, fee, slip).returns)

        # --- walk-forward selection ---
        stitched = np.full(len(df), np.nan)
        picks = []
        for tr0, te0, te1 in wins:
            trm = (df.index >= tr0) & (df.index < te0)
            tem = (df.index >= te0) & (df.index < te1)
            scores = [_sharpe(r[trm], bpy) for r in ret_by_p]
            best = int(np.argmax(scores))
            # 学習区間末尾〜テスト区間に選ばれた pos を割当（境界の建玉を引き継ぐ）
            stitched[tem] = pos_by_p[best].to_numpy(dtype=float)[tem]
            picks.append({"test_from": str(te0.date()), "params": params[best]})
        stitched = pd.Series(stitched, index=df.index)
        res = bt.run(df_oos, stitched[oos_mask].fillna(0.0), fee, slip)
        m = bt.metrics(res, bpy)

        # --- 参考: 全パラメータの OOS 期間成績の分布（頑健性） ---
        full_sh = [bt.metrics(bt.Result(r[oos_mask], p.shift(1)[oos_mask].fillna(0),
                                        p.diff().abs()[oos_mask].fillna(0), 0.0), bpy)["sharpe"]
                   for r, p in zip(ret_by_p, pos_by_p)]
        lo, hi = sharpe_ci(m["sharpe"], years_oos)
        rows.append({
            "strategy": spec.name, "style": spec.style, "n_params": len(params),
            **m, "sharpe_ci_lo": lo, "sharpe_ci_hi": hi,
            "param_sharpe_median": float(np.median(full_sh)),
            "param_sharpe_best_hindsight": float(np.max(full_sh)),
            "param_share_positive": float(np.mean(np.array(full_sh) > 0)),
        })
        equities[spec.name] = res.equity
        choices[spec.name] = picks

    # --- DCA (毎週) ---
    every = max(1, int(round(7 * bpy / 365)))
    res = bt.run_dca(df_oos, every, fee, slip)
    m = bt.metrics(res, bpy)
    lo, hi = sharpe_ci(m["sharpe"], years_oos)
    rows.append({"strategy": "dca_weekly", "style": "積立", "n_params": 1, **m,
                 "sharpe_ci_lo": lo, "sharpe_ci_hi": hi,
                 "param_sharpe_median": m["sharpe"], "param_sharpe_best_hindsight": m["sharpe"],
                 "param_share_positive": float(m["sharpe"] > 0)})
    equities["dca_weekly"] = res.equity

    table = pd.DataFrame(rows).set_index("strategy")
    eq = pd.DataFrame(equities)
    rets = eq.pct_change().dropna()
    table["p_not_better_than_bh"] = [
        np.nan if c == "buy_hold" else sharpe_diff_bootstrap(rets[c], rets["buy_hold"], bpy,
                                                             block=max(30, bpy // 12))
        for c in table.index]
    yearly = eq.resample("YE").last().pct_change()
    yearly.iloc[0] = eq.resample("YE").last().iloc[0] - 1
    return {"tf": tf, "pair": pair, "oos_from": str(oos_start.date()),
            "oos_to": str(df.index[-1].date()), "years_oos": years_oos,
            "bars": len(df), "table": table, "equity": eq, "yearly": yearly,
            "choices": choices}


def _fmt_table(t: pd.DataFrame) -> str:
    cols = {
        "style": "スタイル", "cagr": "CAGR", "total_return": "累計", "max_dd": "最大DD",
        "sharpe": "Sharpe", "sharpe_ci_lo": "SR95%下限", "calmar": "Calmar",
        "trades": "取引数", "win_rate": "勝率", "exposure": "保有率",
        "turnover_per_year": "回転/年", "param_sharpe_median": "全パラSR中央値",
        "param_share_positive": "SR>0パラ比率",
        "p_not_better_than_bh": "P(SR≦ガチホ)",
    }
    pct = {"cagr", "total_return", "max_dd", "win_rate", "exposure", "param_share_positive"}
    t = t.sort_values("sharpe", ascending=False)
    head = "| 戦略 | " + " | ".join(cols.values()) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [head, sep]
    for name, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "style":
                cells.append(str(v))
            elif isinstance(v, float) and not np.isfinite(v):
                cells.append("-")
            elif c in pct:
                cells.append(f"{v:.0%}" if c in {"win_rate", "exposure", "param_share_positive"}
                             else f"{v:+.1%}")
            elif c == "p_not_better_than_bh":
                cells.append(f"{v:.2f}")
            elif c == "trades":
                cells.append(f"{int(v)}")
            else:
                cells.append(f"{v:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(results: list[dict], fee: float, slip: float, train_years: float,
                 test_months: int) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    out = ["# 取引スタイル比較レポート（ウォークフォワード・アウトオブサンプル）", "",
           f"- コスト: 手数料 {fee:.2%} + スリッページ {slip:.2%} / 片道（ポジション変化量に比例）",
           f"- 学習 {train_years} 年 → テスト {test_months} ヶ月 のローリング。"
           "表の数値はすべてテスト区間をつなげた成績（パラメータ選択に使っていない期間）",
           "- 現物ロングのみ（空売りなし）。税・最小発注単位・約定拒否は未考慮",
           "- 『全パラSR中央値』= 全パラメータ候補をOOS期間に適用したシャープの中央値。"
           "選択結果との差が大きい戦略はパラメータ依存（過剰最適化リスク）が高い",
           "- 『P(SR≦ガチホ)』= ブロック・ブートストラップで推定した、シャープがガチホ以下である確率。"
           "0.05未満でなければ『ガチホより優位』とは統計的に言えない", ""]
    for r in results:
        out += [f"## {r['pair']} / {r['tf']}  （OOS {r['oos_from']} 〜 {r['oos_to']}, "
                f"{r['years_oos']:.1f}年, 全{r['bars']}本）", "",
                _fmt_table(r["table"]), "", "### 年別リターン（OOS）", ""]
        y = r["yearly"].copy()
        y.index = y.index.year
        out.append("| 年 | " + " | ".join(y.columns) + " |")
        out.append("|" + "---|" * (len(y.columns) + 1))
        for yr, row in y.iterrows():
            out.append(f"| {yr} | " + " | ".join(f"{v:+.0%}" for v in row) + " |")
        out.append("")
    p = REPORT_DIR / "report.md"
    p.write_text("\n".join(out), encoding="utf-8")
    for r in results:
        r["table"].to_csv(REPORT_DIR / f"summary_{r['tf']}.csv")
        r["equity"].to_csv(REPORT_DIR / f"equity_{r['tf']}.csv")
        (REPORT_DIR / f"param_choices_{r['tf']}.json").write_text(
            json.dumps(r["choices"], ensure_ascii=False, indent=1, default=str),
            encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="btc_jpy")
    ap.add_argument("--timeframes", nargs="+", default=["1day", "4hour"])
    ap.add_argument("--start", default="2017-06-01")
    ap.add_argument("--train-years", type=float, default=2.0)
    ap.add_argument("--test-months", type=int, default=6)
    ap.add_argument("--fee", type=float, default=bt.DEFAULT_FEE)
    ap.add_argument("--slippage", type=float, default=bt.DEFAULT_SLIPPAGE)
    a = ap.parse_args()
    results = [evaluate_timeframe(tf, a.pair, a.start, a.train_years, a.test_months,
                                  a.fee, a.slippage) for tf in a.timeframes]
    p = write_report(results, a.fee, a.slippage, a.train_years, a.test_months)
    for r in results:
        print(f"\n== {r['pair']} {r['tf']} OOS {r['oos_from']}..{r['oos_to']} ==")
        print(r["table"][["style", "cagr", "max_dd", "sharpe", "sharpe_ci_lo",
                          "param_sharpe_median", "trades"]]
              .sort_values("sharpe", ascending=False).round(3).to_string())
    print(f"\nreport: {p}")


if __name__ == "__main__":
    main()
