import numpy as np
import pandas as pd

AUTHOR = "gemini"
NAME = "downside_vol_trend"
TIMEFRAME = "1day"


def signal(df: pd.DataFrame) -> pd.Series:
    """df は確定足（open/high/low/close/volume、UTC）。
    戻り値は各足の確定直後に持つポジション比率 0.0〜1.0。
    """
    if df.empty:
        return pd.Series(dtype=float, index=df.index)

    close = df["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    # 1. 段階的EMAトレンドフィルター (短期25日・長期100日)
    ema_fast = close.ewm(span=25, adjust=False).mean()
    ema_slow = close.ewm(span=100, adjust=False).mean()

    cond_price = (close > ema_slow).astype(float)
    cond_cross = (ema_fast > ema_slow).astype(float)
    trend_score = 0.5 * (cond_price + cond_cross)
    valid = pd.Series(np.arange(len(df)) >= 100, index=df.index)
    trend_score = trend_score.where(valid, 0.0)

    # 2. 30日下方ボラティリティ（負のリターンのみでリスク計測）
    neg_ret_sq = np.minimum(log_ret.fillna(0.0), 0.0) ** 2
    down_vol = np.sqrt(neg_ret_sq.rolling(window=30, min_periods=30).mean() * 365.0)

    # 目標下方年率ボラ 35%（全ボラ50%の理論対称値 0.50 / sqrt(2)）
    target_down_vol = 0.35
    vol_scale = pd.Series(
        np.where(down_vol > 1e-8, target_down_vol / down_vol, 1.0),
        index=df.index,
    ).where(down_vol.notna(), 0.0).clip(0.0, 1.0)

    raw_target = (trend_score * vol_scale).clip(0.0, 1.0).to_numpy()

    # 3. リバランス不感帯（0.15）
    deadband = 0.15
    pos = np.zeros(len(raw_target), dtype=float)
    current = 0.0
    for i in range(len(raw_target)):
        tgt = raw_target[i]
        if tgt == 0.0:
            current = 0.0
        elif abs(tgt - current) >= deadband or (tgt == 1.0 and current < 1.0):
            current = tgt
        pos[i] = current

    return pd.Series(pos, index=df.index, dtype=float).clip(0.0, 1.0)
