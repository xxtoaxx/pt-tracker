import numpy as np
import pandas as pd

AUTHOR = "gemini"
NAME = "vol_managed_tsmom"
TIMEFRAME = "1day"


def signal(df: pd.DataFrame) -> pd.Series:
    """df は確定足（open/high/low/close/volume、UTC）。
    戻り値は各足の確定直後に持つポジション比率 0.0〜1.0。
    """
    if df.empty:
        return pd.Series(dtype=float, index=df.index)

    close = df["close"].astype(float)
    log_ret = np.log(close / close.shift(1))

    # 1. マルチホライズン・トレンドスコア (20日・60日・120日SMAの等加重平均)
    windows = (20, 60, 120)
    trend_sum = pd.Series(0.0, index=df.index)
    for w in windows:
        sma = close.rolling(window=w, min_periods=w).mean()
        trend_sum = trend_sum + (close > sma).astype(float)
    trend_score = trend_sum / len(windows)
    longest_valid = close.rolling(window=max(windows), min_periods=max(windows)).mean().notna()
    trend_score = trend_score.where(longest_valid, 0.0)

    # 2. 20日実現ボラティリティによる逆ボラ・スケーリング（目標年率ボラ 50%）
    ann_vol = log_ret.rolling(window=20, min_periods=20).std() * np.sqrt(365.0)
    target_vol = 0.50
    vol_scale = pd.Series(
        np.where(ann_vol > 1e-8, target_vol / ann_vol, 0.0),
        index=df.index,
    ).clip(0.0, 1.0).fillna(0.0)

    raw_target = (trend_score * vol_scale).clip(0.0, 1.0).to_numpy()

    # 3. コスト抑制のためのリバランス不感帯（0.15未満の変動は無視、完全撤退0.0は即実行）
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
