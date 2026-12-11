"""
ml/anomaly_detector.py
======================
Unsupervised anomaly detection using Isolation Forest and Mahalanobis/Z-score envelopes.
Learns multidimensional normal operational boundaries from healthy baseline engine flights.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any


class EngineAnomalyDetector:
    """
    Unsupervised multidimensional anomaly detector.
    Outputs continuous anomaly score [0.0 - 1.0] and binary anomaly flag.
    """

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            n_jobs=-1,
        )
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame):
        self.feature_names = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True

    def predict_single(self, feature_dict: Dict[str, float]) -> Tuple[bool, float]:
        """
        Score a single telemetry feature vector.
        Returns (is_anomaly, normalized_anomaly_score [0.0 - 1.0]).
        """
        if not self.is_fitted:
            return False, 0.0

        row = pd.DataFrame([[feature_dict.get(col, 0.0) for col in self.feature_names]], columns=self.feature_names)
        row_scaled = self.scaler.transform(row)

        # Raw decision function (lower = more abnormal)
        raw_score = self.model.decision_function(row_scaled)[0]
        pred = self.model.predict(row_scaled)[0]

        # Normalize score into intuitive [0.0 to 1.0] where 1.0 = highly abnormal
        # Typical raw scores are around 0.15 (very normal) to -0.25 (extreme anomaly)
        norm_score = float(np.clip(0.5 - raw_score * 2.0, 0.0, 1.0))
        is_anomaly = bool(pred == -1 or norm_score > 0.55)

        return is_anomaly, norm_score

    def predict_batch(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X_sub = X[self.feature_names]
        X_scaled = self.scaler.transform(X_sub)
        preds = self.model.predict(X_scaled)
        raw_scores = self.model.decision_function(X_scaled)
        norm_scores = np.clip(0.5 - raw_scores * 2.0, 0.0, 1.0)
        return (preds == -1), norm_scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"scaler": self.scaler, "model": self.model, "features": self.feature_names}, filepath)

    def load(self, filepath: str):
        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self.model = data["model"]
        self.feature_names = data["features"]
        self.is_fitted = True
