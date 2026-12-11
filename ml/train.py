"""
ml/train.py
===========
Trains the early failure detection and prediction pipeline:
1. Fits statistical baseline on healthy engine flights.
2. Extracts rolling, derivative, and cross-interaction features.
3. Trains unsupervised Isolation Forest anomaly detector.
4. Trains multi-class Random Forest failure classifier & Logistic Regression baseline.
5. Saves serialized models into models/ directory.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.feature_engineering import FeatureEngineer
from ml.anomaly_detector import EngineAnomalyDetector
from ml.failure_classifier import EngineFailureClassifier


def train_pipeline(data_path: str = "data/synthetic_engine_data.csv", models_dir: str = "models"):
    print(f"Loading telemetry dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # 1. Separate healthy baseline data
    df_healthy = df[df["failure_type"] == "NONE"].copy()
    print(f"Healthy baseline records: {len(df_healthy)}")

    # 2. Fit feature engineering baseline
    print("Fitting feature engineering baseline...")
    fe = FeatureEngineer()
    fe.fit_baseline(df_healthy)

    print("Extracting features across full dataset...")
    X_features = fe.extract_features(df)
    y_failure_type = df["failure_type"]
    y_target = df["target"]

    # 3. Train Unsupervised Anomaly Detector (Isolation Forest)
    print("Training Isolation Forest Anomaly Detector...")
    healthy_indices = df[df["failure_type"] == "NONE"].index
    X_healthy_features = X_features.loc[healthy_indices]

    anomaly_detector = EngineAnomalyDetector(contamination=0.05, random_state=42)
    anomaly_detector.fit(X_healthy_features)

    # 4. Train Supervised Multi-class Failure Classifier
    print("Training Random Forest & Logistic Regression Classifiers...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y_failure_type, test_size=0.25, random_state=42, stratify=y_failure_type
    )

    classifier = EngineFailureClassifier(random_state=42)
    classifier.fit(X_train, y_train)

    # 5. Save all models and baseline metadata
    os.makedirs(models_dir, exist_ok=True)
    anomaly_path = os.path.join(models_dir, "isolation_forest.pkl")
    classifier_path = os.path.join(models_dir, "failure_classifier.pkl")
    fe_path = os.path.join(models_dir, "feature_engineer.pkl")

    anomaly_detector.save(anomaly_path)
    classifier.save(classifier_path)
    joblib.dump(fe, fe_path)

    print(f"Models successfully trained and saved to {models_dir}/:")
    print(f" - {anomaly_path}")
    print(f" - {classifier_path}")
    print(f" - {fe_path}")

    return anomaly_detector, classifier, fe, X_test, y_test


if __name__ == "__main__":
    train_pipeline()
