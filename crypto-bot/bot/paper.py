"""ペーパー取引（実資金・APIキー不使用）。

動作:
  1. bitbank 公開APIから確定足を取得し、戦略の目標ポジション比率を計算
  2. 現在の仮想ポートフォリオ（JPY/BTC）との差が閾値を超えたら、
     現在の板の最良気配（買いは ask、売りは bid）＋手数料で仮想約定
  3. 状態を paper_state/<name>/state.json、約定を trades.csv、資産推移を equity.csv に記録

同じ確定足で二重に売買しない（last_bar を保存）。cron 等で --once を定期実行するか、
--loop で常駐させる。

例:
  python -m bot.paper --once                               # 既定: trend_voltarget, 1day
  python -m bot.paper --strategy tsmom --params '{"lookback":60}' --loop
  python -m bot.paper --status
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from . import backtest as bt
from . import data
from .strategies import registry
from .validate import TF_SCALE, _sharpe

STATE_ROOT = Path(__file__).resolve().parent.parent / "paper_state"


def choose_params(spec, df, bpy: int, train_years: float, fee: float, slip: float) -> dict:
    """検証と同じ規則: 直近 train_years 年でシャープ最大のパラメータ。"""
    cutoff = df.index[-1] - np.timedelta64(int(train_years * 365), "D")
    mask = df.index >= cutoff
    best, best_s = {}, -np.inf
    for p in spec.params():
        r = bt.run(df, spec.fn(df, **p).astype(float), fee, slip).returns[mask]
        s = _sharpe(r, bpy)
        if s > best_s:
            best, best_s = p, s
    return best


class PaperAccount:
    def __init__(self, name: str, initial_jpy: float):
        self.dir = STATE_ROOT / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.json"
        if self.path.exists():
            self.s = json.loads(self.path.read_text())
        else:
            self.s = {"jpy": initial_jpy, "coin": 0.0, "initial_jpy": initial_jpy,
                      "last_bar": None, "params": None, "created": _now()}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.s, indent=1, ensure_ascii=False))

    def equity(self, price: float) -> float:
        return self.s["jpy"] + self.s["coin"] * price

    def _log(self, fname: str, row: dict) -> None:
        p = self.dir / fname
        new = not p.exists()
        with p.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def rebalance(self, target: float, bid: float, ask: float, mid: float,
                  fee: float, min_change: float, min_order_coin: float) -> dict | None:
        eq = self.equity(mid)
        cur = self.s["coin"] * mid / eq if eq > 0 else 0.0
        diff = target - cur
        if abs(diff) < min_change and not (target == 0 and self.s["coin"] > 0):
            return None
        if diff > 0:  # buy at ask
            spend = min(diff * eq, self.s["jpy"])
            qty = spend * (1 - fee) / ask
            if qty < min_order_coin:
                return None
            self.s["jpy"] -= spend
            self.s["coin"] += qty
            side, price, cost = "buy", ask, spend * fee
        else:  # sell at bid
            qty = self.s["coin"] if target == 0 else min(-diff * eq / mid, self.s["coin"])
            if qty < min_order_coin:
                return None
            proceeds = qty * bid
            self.s["coin"] -= qty
            self.s["jpy"] += proceeds * (1 - fee)
            side, price, cost = "sell", bid, proceeds * fee
        t = {"time": _now(), "side": side, "qty": round(qty, 8), "price": price,
             "fee_jpy": round(cost, 2), "target": round(target, 4),
             "before": round(cur, 4), "equity_jpy": round(self.equity(mid), 2)}
        self._log("trades.csv", t)
        return t


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def step(a: argparse.Namespace) -> None:
    bpy = data.BARS_PER_YEAR[a.timeframe]
    spec = {s.name: s for s in registry(bpy, TF_SCALE[a.timeframe])}[a.strategy]
    df = data.load(a.pair, a.timeframe, start=a.start)
    acct = PaperAccount(a.name or f"{a.pair}_{a.timeframe}_{a.strategy}", a.initial_jpy)

    acct.s["pair"] = a.pair
    bar = str(df.index[-1])
    if acct.s["last_bar"] == bar and not a.force:
        print(f"[skip] 確定足 {bar} は処理済み")
        return

    if a.params == "auto":
        # 再選択は reselect_days ごと（検証のテスト区間長に相当）
        last = acct.s.get("params_chosen_at")
        due = (last is None or
               (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(last)).days
               >= a.reselect_days)
        if due or acct.s.get("params") is None:
            acct.s["params"] = choose_params(spec, df, bpy, a.train_years, a.fee, a.slippage)
            acct.s["params_chosen_at"] = _now()
        params = acct.s["params"]
    else:
        params = json.loads(a.params)
        acct.s["params"] = params

    target = float(spec.fn(df, **params).astype(float).iloc[-1])
    if not np.isfinite(target):
        target = 0.0
    tk = data.fetch_ticker(a.pair)
    bid, ask = tk["buy"], tk["sell"]
    mid = (bid + ask) / 2
    t = acct.rebalance(target, bid, ask, mid, a.fee, a.min_change, a.min_order)
    acct.s["last_bar"] = bar
    acct.save()
    eq = acct.equity(mid)
    acct._log("equity.csv", {"time": _now(), "bar": bar, "price": mid,
                             "jpy": round(acct.s["jpy"], 2), "coin": acct.s["coin"],
                             "equity_jpy": round(eq, 2), "target": round(target, 4)})
    msg = f"{t['side']} {t['qty']} @ {t['price']:,.0f}" if t else "no trade"
    print(f"[{_now()}] bar={bar} {a.strategy}{params} target={target:.2f} -> {msg} | "
          f"equity={eq:,.0f} JPY ({eq / acct.s['initial_jpy'] - 1:+.2%})")


def status(a: argparse.Namespace) -> None:
    if not STATE_ROOT.exists():
        print("no paper accounts")
        return
    tk = {}
    for d in sorted(STATE_ROOT.iterdir()):
        p = d / "state.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        pair = s.get("pair", "btc_jpy")
        if pair not in tk:
            tk[pair] = data.fetch_ticker(pair)["last"]
        eq = s["jpy"] + s["coin"] * tk[pair]
        print(f"{d.name}: equity={eq:,.0f} JPY ({eq / s['initial_jpy'] - 1:+.2%}) "
              f"jpy={s['jpy']:,.0f} coin={s['coin']:.6f} params={s['params']} "
              f"last_bar={s['last_bar']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="btc_jpy")
    ap.add_argument("--timeframe", default="1day")
    ap.add_argument("--strategy", default="trend_voltarget")
    ap.add_argument("--params", default="auto",
                    help='"auto"（直近の学習期間で選択）または JSON')
    ap.add_argument("--train-years", type=float, default=2.0)
    ap.add_argument("--reselect-days", type=int, default=182)
    ap.add_argument("--start", default="2017-06-01")
    ap.add_argument("--initial-jpy", type=float, default=1_000_000)
    ap.add_argument("--fee", type=float, default=bt.DEFAULT_FEE)
    ap.add_argument("--slippage", type=float, default=bt.DEFAULT_SLIPPAGE)
    ap.add_argument("--min-change", type=float, default=0.05,
                    help="この比率未満のポジション差は売買しない（手数料抑制）")
    ap.add_argument("--min-order", type=float, default=0.0001, help="最小発注数量(BTC)")
    ap.add_argument("--name", default=None, help="口座名（複数戦略の並行比較用）")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=600, help="--loop の確認間隔(秒)")
    ap.add_argument("--force", action="store_true", help="同一足でも再処理")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.live:
        raise SystemExit("実発注は未実装です。ペーパー取引で一定期間の検証後に別途実装します。")
    if a.status:
        return status(a)
    if a.loop:
        while True:
            try:
                step(a)
            except Exception as e:  # noqa: BLE001  常駐時は落とさずログ
                print(f"[{_now()}] error: {e}")
            time.sleep(a.interval)
    step(a)


if __name__ == "__main__":
    main()
