"""BTC 地合いフィルター × 自銘柄ボラ調整（lab/research2.py の F、近傍36通りで頑健性確認済み）。

仮説: 暗号資産は BTC を中心に同じ方向へ動き、アルトは BTC に遅れる。
      BTC の中期トレンドが上向きのときだけ持てば、全銘柄の大きな下げを避けられる。
      持つ量は自銘柄の値動きの荒さに反比例させ、荒れた局面の損失を抑える。
"""
import numpy as np
import pandas as pd

AUTHOR = "claude"
NAME = "BTC地合い×ボラ調整"
TIMEFRAME = "1day"


def _trend(c: pd.Series, wins=(20, 60, 120)) -> pd.Series:
    s = sum((c > c.rolling(w, min_periods=w).mean()).astype(float) for w in wins) / len(wins)
    return s.where(c.rolling(max(wins), min_periods=max(wins)).mean().notna(), 0.0)


def signal(df: pd.DataFrame, market: pd.DataFrame | None = None) -> pd.Series:
    c = df["close"].astype(float)
    btc = (market["close"] if market is not None else df["close"]).astype(float)
    gate = _trend(btc).reindex(c.index).fillna(0.0)
    vol = np.log(c).diff().rolling(20, min_periods=20).std() * np.sqrt(365)
    size = (0.8 / vol).clip(0, 1).fillna(0.0)
    tgt = (gate * size).clip(0, 1).to_numpy()
    pos, cur = np.zeros(len(tgt)), 0.0
    for i, t in enumerate(tgt):           # 相対25%未満の変化は売買しない（コスト対策）
        if t == 0.0:
            cur = 0.0
        elif cur == 0.0 or abs(t - cur) / cur >= 0.25:
            cur = t
        pos[i] = cur
    return pd.Series(pos, index=df.index)
