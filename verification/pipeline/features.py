from __future__ import annotations
import pandas as pd
import numpy as np
import networkx as nx
from typing import Tuple

def time_series_features(tx: pd.DataFrame) -> pd.DataFrame:
    df = tx.copy()
    df["date"] = df["timestamp"].dt.date
    agg = df.groupby(["sender_id", "date"]).agg(
        daily_tx_count=("tx_id", "count"),
        daily_amount_sum=("amount", "sum"),
        daily_amount_mean=("amount", "mean"),
    ).reset_index()
    # Join back to tx
    df = df.merge(agg, on=["sender_id", "date"], how="left")
    df.drop(columns=["date"], inplace=True)
    return df[["tx_id", "daily_tx_count", "daily_amount_sum", "daily_amount_mean"]]

def peer_group_features(tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    df = tx.merge(customers, left_on="sender_id", right_on="customer_id", how="left")
    # Segment-level stats on amount
    seg_stats = df.groupby("segment").agg(
        seg_amount_mean=("amount", "mean"),
        seg_amount_std=("amount", "std")
    ).reset_index()
    df = df.merge(seg_stats, on="segment", how="left")
    df["seg_amount_std"] = df["seg_amount_std"].fillna(1.0)
    df["peer_z_amount"] = (df["amount"] - df["seg_amount_mean"]) / df["seg_amount_std"]
    return df[["tx_id", "peer_z_amount", "base_risk"]].fillna(0)

def build_graph(tx: pd.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    # Use sender/receiver numeric IDs after tokenization
    edges = tx[["sender_id", "receiver_id", "amount"]].values.tolist()
    for s, r, amt in edges:
        if g.has_edge(s, r):
            g[s][r]["weight"] += float(amt)
            g[s][r]["count"] += 1
        else:
            g.add_edge(s, r, weight=float(amt), count=1)
    return g

def graph_features(tx: pd.DataFrame, g: nx.DiGraph) -> pd.DataFrame:
    # Compute simple node metrics
    in_deg = dict(g.in_degree())
    out_deg = dict(g.out_degree())
    pagerank = nx.pagerank(g, alpha=0.85) if g.number_of_nodes() > 0 else {}

    df = tx.copy()
    df["sender_out_deg"] = df["sender_id"].map(out_deg).fillna(0)
    df["sender_in_deg"] = df["sender_id"].map(in_deg).fillna(0)
    df["sender_pagerank"] = df["sender_id"].map(pagerank).fillna(0)
    return df[["tx_id", "sender_out_deg", "sender_in_deg", "sender_pagerank"]]

def build_feature_matrix(tx: pd.DataFrame, customers: pd.DataFrame) -> Tuple[pd.DataFrame, nx.DiGraph]:
    ts = time_series_features(tx)
    peer = peer_group_features(tx, customers)
    g = build_graph(tx)
    gf = graph_features(tx, g)

    X = tx[["tx_id", "amount"]].merge(ts, on="tx_id")                                .merge(peer, on="tx_id")                                .merge(gf, on="tx_id")
    # Country high-risk indicator (illustrative)
    X["is_high_risk_country"] = tx["country"].isin({"IR","KP","SY","RU","VE"}).astype(int).values
    X = X.set_index("tx_id")
    return X, g

