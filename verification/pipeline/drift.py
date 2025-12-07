from __future__ import annotations
import pandas as pd
import numpy as np
import json
from typing import Dict

def compute_feature_stats(X: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats = {}
    for col in X.columns:
        s = X[col].astype(float)
        stats[col] = {
            "mean": float(s.mean()),
            "std": float(s.std(ddof=0) if s.std(ddof=0) == s.std(ddof=0) else 0.0),
            "min": float(s.min()),
            "max": float(s.max()),
            "q10": float(s.quantile(0.1)),
            "q50": float(s.quantile(0.5)),
            "q90": float(s.quantile(0.9)),
        }
    return stats

def save_stats(stats: Dict, path: str):
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)

def load_stats(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)

def psi(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    # Population Stability Index
    b = baseline.astype(float)
    c = current.astype(float)
    # Build quantile bins from baseline
    try:
        cuts = np.unique(np.quantile(b, np.linspace(0,1,bins+1)))
    except Exception:
        return 0.0
    if len(cuts) < 3:
        return 0.0

    b_counts, _ = np.histogram(b, bins=cuts)
    c_counts, _ = np.histogram(c, bins=cuts)

    b_perc = b_counts / max(1, b_counts.sum())
    c_perc = c_counts / max(1, c_counts.sum())

    # Avoid zeros
    eps = 1e-6
    b_perc = np.clip(b_perc, eps, None)
    c_perc = np.clip(c_perc, eps, None)

    return float(np.sum((c_perc - b_perc) * np.log(c_perc / b_perc)))

def compute_psi_report(X_baseline: pd.DataFrame, X_current: pd.DataFrame) -> Dict[str, float]:
    report = {}
    for col in X_baseline.columns:
        if col in X_current.columns:
            report[col] = psi(X_baseline[col], X_current[col])
    report["psi_max"] = max(report.values()) if report else 0.0
    return report

