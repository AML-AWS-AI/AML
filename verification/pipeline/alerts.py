from __future__ import annotations
import pandas as pd

def generate_alerts(scores: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    df = scores.copy()
    df["alert"] = (df["risk_score"] >= threshold).astype(int)
    return df[df["alert"] == 1].sort_values("risk_score", ascending=False)

