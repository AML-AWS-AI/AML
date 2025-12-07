from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

class UnsupervisedAnomalyModel:
    def __init__(self, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=200, contamination=0.02, random_state=random_state
        )

    def fit(self, X: pd.DataFrame):
        self.model.fit(X)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        # IsolationForest: higher == less anomalous in decision_function.
        # Convert to anomaly score in [0,1] where higher == more anomalous.
        raw = -self.model.decision_function(X)
        # Min-max scale
        mn, mx = raw.min(), raw.max()
        if mx - mn < 1e-9:
            return np.zeros(len(raw))
        return (raw - mn) / (mx - mn)

class SemiSupervisedCalibrator:
    def __init__(self, random_state: int = 42):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=300, max_depth=None, random_state=random_state, class_weight="balanced"
            ))
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.pipeline.fit(X, y)
        return self

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

def train_calibrator_with_holdout(X: pd.DataFrame, y: np.ndarray, random_state: int = 42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = SemiSupervisedCalibrator(random_state=random_state).fit(X_train, y_train)
    return model, (X_val, y_val)

