from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

def classification_metrics(pred_df: pd.DataFrame, labels: pd.Series, pred_col: str = "alert"):
    y_true = labels.loc[pred_df.index].astype(int).to_numpy()
    y_pred = pred_df[pred_col].astype(int).to_numpy()

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
    }

def compare_ai_vs_rules(ai_alerts: pd.DataFrame, rule_alerts: pd.DataFrame, labels: pd.Series):
    # Align indices
    ai = ai_alerts.copy()
    rules = rule_alerts.set_index("tx_id").copy()
    rules = rules.loc[labels.index]
    ai_pred = pd.DataFrame(index=labels.index)
    ai_pred["alert"] = 0
    ai_pred.loc[ai.index, "alert"] = 1

    rule_pred = pd.DataFrame(index=labels.index)
    rule_pred["alert"] = rules["rule_alert"].astype(int).values

    ai_metrics = classification_metrics(ai_pred, labels)
    rule_metrics = classification_metrics(rule_pred, labels)

    return {
        "ai": ai_metrics,
        "rules": rule_metrics,
        "false_positive_reduction": rule_metrics["false_positive_rate"] - ai_metrics["false_positive_rate"],
        "true_positive_gain": ai_metrics["true_positive_rate"] - rule_metrics["true_positive_rate"],
    }

