"""
ml/failure_classifier.py
========================
Multi-class engine failure mode classifier and failure probability estimator.
Uses Random Forest as primary non-linear classifier and Logistic Regression as baseline.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Tuple, List


FAILURE_CLASSES = [
    "NONE",
    "OVERHEATING",
    "LOW_OIL_PRESSURE",
    "FUEL_SYSTEM",
    "BEARING_VIBRATION",
    "MISFIRE",
]


class EngineFailureClassifier:
    """
    Classifies probable failure mode and estimates failure probability.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.rf_model = RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self.baseline_lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
        self.feature_names: List[str] = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)

        self.rf_model.fit(X_scaled, y)
        self.baseline_lr.fit(X_scaled, y)
        self.is_fitted = True

    def predict_single(self, feature_dict: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict probable failure mode, probabilities, and severity.
        """
        if not self.is_fitted:
            return {
                "predicted_failure": "NONE",
                "failure_probability": 0.0,
                "class_probabilities": {c: 0.0 for c in FAILURE_CLASSES},
                "severity": "NORMAL",
            }

        row = pd.DataFrame([[feature_dict.get(col, 0.0) for col in self.feature_names]], columns=self.feature_names)
        row_scaled = self.scaler.transform(row)

        pred_class = self.rf_model.predict(row_scaled)[0]
        probs = self.rf_model.predict_proba(row_scaled)[0]

        class_probs = {}
        for c, p in zip(self.rf_model.classes_, probs):
            class_probs[str(c)] = float(p)

        # Probability of any failure occurring
        prob_healthy = class_probs.get("NONE", 1.0)
        failure_prob = float(np.clip(1.0 - prob_healthy, 0.0, 1.0))

        # Determine severity level
        if failure_prob < 0.15:
            severity = "NORMAL"
        elif failure_prob < 0.50:
            severity = "EARLY_WARNING"
        elif failure_prob < 0.80:
            severity = "HIGH_RISK"
        else:
            severity = "CRITICAL"

        # If healthy probability is high, reported failure is NONE
        if pred_class != "NONE" and class_probs.get(pred_class, 0.0) < 0.25:
            pred_class = "NONE"

        return {
            "predicted_failure": pred_class,
            "failure_probability": failure_prob,
            "class_probabilities": class_probs,
            "severity": severity,
        }

    def get_feature_importances(self) -> Dict[str, float]:
        """Return global feature importances from the trained Random Forest model."""
        if not self.is_fitted:
            return {}
        importances = self.rf_model.feature_importances_
        return dict(sorted(zip(self.feature_names, map(float, importances)), key=lambda x: x[1], reverse=True))

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "rf_model": self.rf_model,
            "lr_model": self.baseline_lr,
            "features": self.feature_names,
        }, filepath)

    def load(self, filepath: str):
        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self.rf_model = data["rf_model"]
        self.baseline_lr = data["lr_model"]
        self.feature_names = data["features"]
        self.is_fitted = True
