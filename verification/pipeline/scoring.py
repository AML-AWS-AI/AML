from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
from .models import UnsupervisedAnomalyModel, train_calibrator_with_holdout
from .features import build_feature_matrix

def graph_risk_scores(tx: pd.DataFrame, g: nx.DiGraph) -> pd.Series:
    # Lightweight heuristic graph risk: normalize sender out-degree and pagerank
    # for demonstration. Replace with richer GNN/flow anomaly in production.
    out_deg = dict(g.out_degree())
    pr = nx.pagerank(g, alpha=0.85) if g.number_of_nodes() > 0 else {}
    s_out = tx["sender_id"].map(out_deg).fillna(0).astype(float)
    s_pr = tx["sender_id"].map(pr).fillna(0).astype(float)

    # Normalize to 0-1
    def norm(s):
        mn, mx = s.min(), s.max()
        if mx - mn < 1e-9:
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - mn) / (mx - mn)

    return 0.6*norm(s_out) + 0.4*norm(s_pr)

def ensemble_scores(anom: np.ndarray, graph: np.ndarray, calib: np.ndarray,
                    w_anom=0.4, w_graph=0.3, w_calib=0.3) -> np.ndarray:
    return (w_anom*anom + w_graph*graph + w_calib*calib)

def train_and_score(tx: pd.DataFrame, customers: pd.DataFrame,
                    weights=(0.4,0.3,0.3), random_state: int = 42):
    X, g = build_feature_matrix(tx, customers)

    # Unsupervised
    u = UnsupervisedAnomalyModel(random_state=random_state).fit(X)
    anom_score = u.score(X)

    # Graph risk
    g_score = graph_risk_scores(tx, g).reindex(X.index).fillna(0).to_numpy()

    # Semi-supervised calibrator uses synthetic or historical labels if present
    if "label_suspicious" in tx.columns:
        y = tx.set_index("tx_id")["label_suspicious"].reindex(X.index).fillna(0).astype(int).to_numpy()
    else:
        y = np.zeros(len(X), dtype=int)

    calib_model, _ = train_calibrator_with_holdout(X, y, random_state=random_state)
    calib_score = calib_model.proba(X)

    w_anom, w_graph, w_calib = weights
    risk = ensemble_scores(anom_score, g_score, calib_score, w_anom, w_graph, w_calib)

    out = pd.DataFrame({
        "tx_id": X.index,
        "anomaly_score": anom_score,
        "graph_score": g_score,
        "calib_score": calib_score,
        "risk_score": risk
    }).set_index("tx_id")
    return out

