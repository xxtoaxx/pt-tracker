"""例: 終値が200日移動平均より上なら持つ（基準となる単純な順張り）。"""
import pandas as pd

AUTHOR = "claude"
NAME = "SMA200フィルター（例）"
TIMEFRAME = "1day"


def signal(df: pd.DataFrame) -> pd.Series:
    c = df["close"]
    return (c > c.rolling(200, min_periods=200).mean()).astype(float)
