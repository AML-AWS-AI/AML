from __future__ import annotations
import pandas as pd

def read_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df

def read_customers(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

