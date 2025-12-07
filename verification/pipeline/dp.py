from __future__ import annotations
import pandas as pd
import numpy as np

def add_dp_noise_to_scores(scores: pd.Series, noise_scale: float = 0.05, random_state: int = 42) -> pd.Series:
    rng = np.random.default_rng(random_state)
    # Add small Gaussian noise as a *sanity* proxy for DP output perturbation.
    # This is NOT a full DP guarantee. Use DP-SGD for training in production.
    noise = rng.normal(0, noise_scale, size=len(scores))
    noisy = (scores + noise).clip(0, 1)
    return pd.Series(noisy, index=scores.index)

def distribution_distance(a: pd.Series, b: pd.Series) -> float:
    # Simple L1 distance between histograms
    bins = np.linspace(0,1,21)
    ha, _ = np.histogram(a, bins=bins, density=True)
    hb, _ = np.histogram(b, bins=bins, density=True)
    return float(np.mean(np.abs(ha - hb)))

