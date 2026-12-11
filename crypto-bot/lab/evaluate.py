"""手法ラボの採点機（Claude と Gemini を同じ物差しで比べる）。

戦略ファイル（lab/strategies/*.py）の約束:
    AUTHOR = "gemini"            # "claude" / "gemini" / "human"
    NAME = "短い名前"
    TIMEFRAME = "1day"           # "1day" または "4hour"
    def signal(df: pd.DataFrame, market: pd.DataFrame | None = None) -> pd.Series:
        # df: open/high/low/close/volume（確定足のみ、UTC）
        # market（任意）: 同じ足に揃えた BTC/JPY の確定足（同じ時点までしか渡されない）
        # 戻り値: 各足の確定直後に持つポジション比率 0.0〜1.0（現物ロングのみ）
        ...

使い方:
    python -m lab.evaluate lab/strategies/xxx.py            # 開発期間で採点（何度でも可、全部記録される）
    python -m lab.evaluate lab/strategies/xxx.py --final    # 最終テスト（同じ中身では1回だけ）
    python -m lab.evaluate --leaderboard                    # 成績表

ルール（過剰最適化の対策）:
  * 開発期間 = 〜2025-12-31。最終テスト期間 = 2026-01-01〜（--final でしか見られない）
  * 採点は BTC・ETH・XRP の3銘柄。合格は「3銘柄すべてでバイ＆ホールドよりシャープが高い」かつ
    「BTC で偶然とは言いにくい（p値が 0.05 ÷ その作者の試行回数 未満）」
  * 先読みチェック: データを途中で切って計算し直し、値が変わる戦略は失格
  * 試行はすべて lab/trials.csv に追記される（作者ごとの試行回数が合格ラインを厳しくする）
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bot import backtest as bt
from bot import data as bd
from bot.validate import sharpe_diff_bootstrap

LAB = Path(__file__).resolve().parent
TRIALS = LAB / "trials.csv"
FINALS = LAB / "finals.csv"
DEV_END = pd.Timestamp("2025-12-31 23:59", tz="UTC")
PAIRS = ["btc_jpy", "eth_jpy", "xrp_jpy"]
BPY = {"1day": 365, "4hour": 365 * 6}
FEE, SLIP = 0.0010, 0.0005  # テイカー0.10%＋滑り0.05%（片道、保守的）


def load_strategy(path: str):
    spec = importlib.util.spec_from_file_location("strategy_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k in ("AUTHOR", "NAME", "TIMEFRAME", "signal"):
        if not hasattr(mod, k):
            raise SystemExit(f"{path}: {k} がありません")
    if mod.TIMEFRAME not in BPY:
        raise SystemExit(f"TIMEFRAME は {list(BPY)} のどれか")
    code = Path(path).read_bytes()
    return mod, hashlib.sha256(code).hexdigest()[:12]


def _wants_market(fn) -> bool:
    import inspect
    return "market" in inspect.signature(fn).parameters


def call(fn, df: pd.DataFrame, btc: pd.DataFrame) -> pd.Series:
    """戦略を呼ぶ。market 引数があれば、df と同じ足・同じ時点までの BTC を渡す。"""
    if _wants_market(fn):
        m = btc.reindex(df.index, method="ffill")
        return fn(df, market=m)
    return fn(df)


def lookahead_check(fn, df: pd.DataFrame, btc: pd.DataFrame, n_cuts: int = 8) -> bool:
    """途中で切ったデータで計算した最後の値が、全データで計算した同じ足の値と一致するか。"""
    full = call(fn, df, btc).reindex(df.index).fillna(0).clip(0, 1)
    rng = np.random.default_rng(0)
    lo = max(300, len(df) // 4)
    for cut in rng.integers(lo, len(df) - 1, n_cuts):
        part = call(fn, df.iloc[:cut], btc[btc.index <= df.index[cut - 1]]).reindex(df.index[:cut]).fillna(0).clip(0, 1)
        if not np.isclose(part.iloc[-1], full.iloc[cut - 1], atol=1e-9):
            return False
    return True


def score(mod, final: bool) -> list[dict]:
    rows = []
    btc_all = bd.load("btc_jpy", mod.TIMEFRAME)
    for pair in PAIRS:
        df = bd.load(pair, mod.TIMEFRAME)
        dev = df[df.index <= DEV_END]
        btc_dev = btc_all[btc_all.index <= DEV_END]
        ok = lookahead_check(mod.signal, dev, btc_dev)
        if final:
            # 最終テスト: 開発期間のデータも渡す（指標の助走用）が、採点は2026年以降だけ
            pos = call(mod.signal, df, btc_all).reindex(df.index).fillna(0).clip(0, 1)
            res = bt.run(df, pos, FEE, SLIP)
            mask = df.index > DEV_END
        else:
            pos = call(mod.signal, dev, btc_dev).reindex(dev.index).fillna(0).clip(0, 1)
            res = bt.run(dev, pos, FEE, SLIP)
            mask = slice(None)
        r = res.returns[mask]
        sub = (df if final else dev)
        bh = sub["close"].pct_change().fillna(0)[mask]
        bpy = BPY[mod.TIMEFRAME]
        sr = lambda x: float(x.mean() / x.std() * np.sqrt(bpy)) if x.std() > 0 else 0.0
        eq, beq = (1 + r).cumprod(), (1 + bh).cumprod()
        yrs = len(r) / bpy
        rows.append({
            "pair": pair, "from": str(r.index[0].date()), "to": str(r.index[-1].date()),
            "cagr": eq.iloc[-1] ** (1 / yrs) - 1, "bh_cagr": beq.iloc[-1] ** (1 / yrs) - 1,
            "sharpe": sr(r), "bh_sharpe": sr(bh),
            "max_dd": float((eq / eq.cummax() - 1).min()),
            "bh_dd": float((beq / beq.cummax() - 1).min()),
            "exposure": float(res.position[mask].mean()),
            "turnover_per_year": float(res.turnover[mask].sum() / yrs),
            "p_vs_bh": sharpe_diff_bootstrap(r.astype(float), bh.astype(float), bpy, block=30 if mod.TIMEFRAME == "1day" else 180,
                                             n_boot=1000),
            "lookahead_ok": ok,
        })
    return rows


EXTRA = LAB / "extra_trials.csv"  # 採点機の外で行った探索の変種数（正直に申告する）


def n_trials(author: str) -> int:
    n = 0
    if TRIALS.exists():
        t = pd.read_csv(TRIALS)
        n += int(t.loc[t["author"] == author, "hash"].nunique())
    if EXTRA.exists():
        e = pd.read_csv(EXTRA)
        n += int(e.loc[e["author"] == author, "count"].sum())
    return n


def verdict(rows: list[dict], trials: int) -> tuple[bool, str]:
    if not all(r["lookahead_ok"] for r in rows):
        return False, "失格（先読みあり）"
    beat = all(r["sharpe"] > r["bh_sharpe"] for r in rows)
    alpha = 0.05 / max(trials, 1)
    btc = next(r for r in rows if r["pair"] == "btc_jpy")
    sig = btc["p_vs_bh"] < alpha
    if beat and sig:
        return True, f"合格（3銘柄でB&H超え、BTC p={btc['p_vs_bh']:.3f} < {alpha:.4f}）"
    why = [] if beat else ["3銘柄すべてでB&H超えではない"]
    if not sig:
        why.append(f"BTC p={btc['p_vs_bh']:.3f} が基準 {alpha:.4f}（0.05÷試行{trials}回）以上")
    return False, "不合格: " + "／".join(why)


def append(path: Path, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("strategy", nargs="?")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--leaderboard", action="store_true")
    a = ap.parse_args()

    if a.leaderboard:
        if not TRIALS.exists():
            print("まだ試行がありません")
            return
        t = pd.read_csv(TRIALS)
        last = t.sort_values("time").groupby(["author", "name", "hash"]).tail(3)
        g = last.groupby(["author", "name", "hash"]).agg(
            sharpe_min_minus_bh=("edge", "min"), btc_p=("p_vs_bh", "first"), verdict=("verdict", "first"))
        print("作者別の試行回数:", t.groupby("author")["hash"].nunique().to_dict())
        print(g.sort_values("sharpe_min_minus_bh", ascending=False).to_string())
        if FINALS.exists():
            print("\n== 最終テスト ==")
            print(pd.read_csv(FINALS)[["author", "name", "pair", "sharpe", "bh_sharpe", "cagr", "bh_cagr", "max_dd"]].to_string())
        return

    if not a.strategy:
        ap.error("戦略ファイルを指定してください")
    mod, h = load_strategy(a.strategy)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    if a.final:
        if FINALS.exists() and h in set(pd.read_csv(FINALS)["hash"]):
            sys.exit("この中身の戦略は最終テスト済みです（1回だけ）。")
        if not TRIALS.exists() or h not in set(pd.read_csv(TRIALS)["hash"]):
            sys.exit("先に開発期間で採点してください（同じ中身のファイルで）。")
        rows = score(mod, final=True)
        for r in rows:
            r.update(time=now, author=mod.AUTHOR, name=mod.NAME, hash=h)
        append(FINALS, rows)
        title = "最終テスト（2026-01-01〜）"
    else:
        rows = score(mod, final=False)
        trials = n_trials(mod.AUTHOR) + (0 if TRIALS.exists() and h in set(pd.read_csv(TRIALS)["hash"]) else 1)
        ok, msg = verdict(rows, trials)
        for r in rows:
            r.update(time=now, author=mod.AUTHOR, name=mod.NAME, hash=h, trial_no=trials,
                     edge=r["sharpe"] - r["bh_sharpe"], verdict=msg)
        append(TRIALS, rows)
        title = f"開発期間（〜2025-12-31）  {mod.AUTHOR} の {trials} 回目の試行"

    print(f"== {mod.NAME} [{mod.AUTHOR}, {mod.TIMEFRAME}, {h}] {title}")
    for r in rows:
        print(f"  {r['pair']:8s} {r['from']}〜{r['to']}  年率 {r['cagr']:+7.1%}（B&H {r['bh_cagr']:+7.1%}）"
              f"  シャープ {r['sharpe']:.2f}（B&H {r['bh_sharpe']:.2f}）  最大下落 {r['max_dd']:.0%}（B&H {r['bh_dd']:.0%}）"
              f"  保有率 {r['exposure']:.0%}  p {r['p_vs_bh']:.3f}  先読み{'なし' if r['lookahead_ok'] else 'あり✕'}")
    if not a.final:
        print("  →", rows[0]["verdict"])


if __name__ == "__main__":
    main()
