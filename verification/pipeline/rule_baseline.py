from __future__ import annotations
import pandas as pd

HIGH_RISK_COUNTRIES = {"IR","KP","SY","RU","VE"}  # illustrative

def run_rule_engine(tx: pd.DataFrame, amount_threshold: float = 10000, daily_tx_count_threshold: int = 15) -> pd.DataFrame:
    df = tx.copy()
    df["date"] = df["timestamp"].dt.date
    daily_counts = df.groupby(["sender_id", "date"]).size().rename("daily_cnt").reset_index()
    df = df.merge(daily_counts, on=["sender_id", "date"], how="left")

    df["rule_high_amount"] = (df["amount"] >= amount_threshold).astype(int)
    df["rule_velocity"] = (df["daily_cnt"] >= daily_tx_count_threshold).astype(int)
    df["rule_high_risk_country"] = df["country"].isin(HIGH_RISK_COUNTRIES).astype(int)

    df["rule_alert"] = ((df["rule_high_amount"] + df["rule_velocity"] + df["rule_high_risk_country"]) > 0).astype(int)
    return df[["tx_id", "rule_alert", "rule_high_amount", "rule_velocity", "rule_high_risk_country"]]

