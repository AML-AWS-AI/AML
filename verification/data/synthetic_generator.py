from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Optional
import random

HIGH_RISK_COUNTRIES = {"IR", "KP", "SY", "RU", "VE"}  # illustrative only

@dataclass
class SynthConfig:
    n_customers: int = 800
    n_transactions: int = 20000
    seed: int = 42
    suspicious_rate: float = 0.02

def generate_customers(cfg: SynthConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    segments = ["retail", "smb", "corp"]
    geos = ["US-NE", "US-SE", "US-MW", "US-W", "US-SW"]
    customers = pd.DataFrame({
        "customer_id": [f"C{idx:05d}" for idx in range(cfg.n_customers)],
        "segment": rng.choice(segments, size=cfg.n_customers, p=[0.7, 0.25, 0.05]),
        "geo": rng.choice(geos, size=cfg.n_customers),
        "base_risk": rng.beta(2, 8, size=cfg.n_customers),  # mostly low
    })
    return customers

def generate_transactions(cfg: SynthConfig, customers: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 7)
    cust_ids = customers["customer_id"].tolist()
    n = cfg.n_transactions

    # Base amounts: lognormal for realistic skew
    base_amounts = rng.lognormal(mean=6.5, sigma=1.0, size=n)  # ~ 665 avg
    base_amounts = np.clip(base_amounts, 5, 200000)

    # Random times across 60 days
    start = np.datetime64("2025-01-01")
    times = start + rng.integers(0, 60*24*60, size=n).astype("timedelta64[m]")

    # Customer assignment
    sender = rng.choice(cust_ids, size=n)
    receiver = rng.choice(cust_ids, size=n)
    # Ensure some self-avoidance
    receiver = np.where(receiver == sender, rng.choice(cust_ids, size=n), receiver)

    # Countries (mostly US)
    countries = ["US", "US", "US", "US", "CA", "GB", "MX", "IN", "SG"]
    country = rng.choice(countries, size=n)

    tx = pd.DataFrame({
        "tx_id": [f"T{idx:07d}" for idx in range(n)],
        "timestamp": times,
        "sender_id": sender,
        "receiver_id": receiver,
        "amount": base_amounts,
        "channel": rng.choice(["ach", "wire", "card", "rtp"], size=n, p=[0.45, 0.25, 0.2, 0.1]),
        "country": country,
    })

    # Inject suspicious patterns
    s_n = max(1, int(cfg.suspicious_rate * n))
    suspicious_idx = rng.choice(tx.index, size=s_n, replace=False)

    # Pattern 1: structuring-like bursts just below 10k
    burst_idx = suspicious_idx[: s_n // 2]
    tx.loc[burst_idx, "amount"] = rng.uniform(8800, 9990, size=len(burst_idx))
    tx.loc[burst_idx, "channel"] = "wire"

    # Pattern 2: high-risk country transfers + higher amounts
    rest_idx = suspicious_idx[s_n // 2 :]
    if len(rest_idx) > 0:
        hr_countries = list(HIGH_RISK_COUNTRIES)
        tx.loc[rest_idx, "country"] = rng.choice(hr_countries, size=len(rest_idx))
        tx.loc[rest_idx, "amount"] = rng.uniform(20000, 120000, size=len(rest_idx))
        tx.loc[rest_idx, "channel"] = rng.choice(["wire", "rtp"], size=len(rest_idx), p=[0.7, 0.3])

    tx["label_suspicious"] = 0
    tx.loc[suspicious_idx, "label_suspicious"] = 1

    return tx

def generate_all(cfg: Optional[SynthConfig] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or SynthConfig()
    customers = generate_customers(cfg)
    tx = generate_transactions(cfg, customers)
    return customers, tx

def save_csv(customers: pd.DataFrame, tx: pd.DataFrame, out_dir: str) -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    customers.to_csv(os.path.join(out_dir, "customers.csv"), index=False)
    tx.to_csv(os.path.join(out_dir, "transactions.csv"), index=False)

