from __future__ import annotations
import pandas as pd

def normalize_amounts(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["amount"] = tx["amount"].clip(lower=0)
    return tx

def deduplicate(tx: pd.DataFrame) -> pd.DataFrame:
    return tx.drop_duplicates(subset=["tx_id"]).copy()

def tokenize_identifiers(tx: pd.DataFrame) -> pd.DataFrame:
    # Simple deterministic tokenization for demo.
    # Replace with real tokenization service in production.
    tx = tx.copy()
    for col in ["sender_id", "receiver_id"]:
        tx[col] = tx[col].astype("category").cat.codes.astype("int64")
    return tx

