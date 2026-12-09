import numpy as np
import pandas as pd

AUTHOR = "gemini"
NAME = "donchian_vol_cap"
TIMEFRAME = "1day"


def signal(df: pd.DataFrame) -> pd.Series:
    """df は確定足（open/high/low/close/volume、UTC）。
    戻り値は各足の確定直後に持つポジション比率 0.0〜1.0。
    """
    if df.empty:
        return pd.Series(dtype=float, index=df.index)

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    log_ret = np.log(close / close.shift(1))

    # 1. 前日までの高値・安値チャネル（当日を含めない厳密なブレイク判定）
    entry_high = high.shift(1).rolling(window=40, min_periods=40).max()
    exit_low = low.shift(1).rolling(window=20, min_periods=20).min()

    # 2. 20日実現ボラティリティによるサイズ調整（目標年率ボラ 55%、参入時下限 0.25）
    ann_vol = log_ret.rolling(window=20, min_periods=20).std() * np.sqrt(365.0)
    target_vol = 0.55
    vol_scale = (
        pd.Series(
            np.where(ann_vol > 1e-8, target_vol / ann_vol, 1.0),
            index=df.index,
        )
        .clip(0.25, 1.0)
        .where(ann_vol.notna(), 0.0)
        .to_numpy()
    )

    c_arr = close.to_numpy()
    eh_arr = entry_high.to_numpy()
    el_arr = exit_low.to_numpy()

    # 3. レジーム状態遷移 + 不感帯リバランス
    deadband = 0.15
    pos = np.zeros(len(df), dtype=float)
    in_market = False
    current = 0.0

    for i in range(len(df)):
        if np.isnan(eh_arr[i]) or np.isnan(el_arr[i]):
            in_market = False
            current = 0.0
            pos[i] = 0.0
            continue

        if not in_market and c_arr[i] > eh_arr[i]:
            in_market = True
            current = vol_scale[i]
        elif in_market and c_arr[i] < el_arr[i]:
            in_market = False
            current = 0.0
        elif in_market:
            tgt = vol_scale[i]
            if abs(tgt - current) >= deadband or (tgt == 1.0 and current < 1.0):
                current = tgt

        pos[i] = current

    return pd.Series(pos, index=df.index, dtype=float).clip(0.0, 1.0)
