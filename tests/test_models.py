"""
tests/test_models.py
====================
Automated unit tests for trained ML models:
- Isolation Forest anomaly detection
- Multi-class Failure Classifier
- Evaluation metrics compliance (High recall and low false negative rate)
"""

import os
import json
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
from ml.anomaly_detector import EngineAnomalyDetector
from ml.failure_classifier import EngineFailureClassifier


def test_isolation_forest_loading():
    model_path = PROJECT_ROOT / "models" / "isolation_forest.pkl"
    assert model_path.exists(), "Isolation Forest model artifact missing"
    
    ad = EngineAnomalyDetector()
    ad.load(str(model_path))
    assert ad.is_fitted is True
    assert len(ad.feature_names) > 0


def test_failure_classifier_loading():
    model_path = PROJECT_ROOT / "models" / "failure_classifier.pkl"
    assert model_path.exists(), "Failure classifier model artifact missing"
    
    fc = EngineFailureClassifier()
    fc.load(str(model_path))
    assert fc.is_fitted is True
    assert len(fc.feature_names) > 0


def test_evaluation_safety_metrics():
    eval_file = PROJECT_ROOT / "models" / "evaluation_report.json"
    assert eval_file.exists(), "Evaluation report missing"
    
    with open(eval_file, "r") as f:
        metrics = json.load(f)
    
    bin_metrics = metrics["binary_metrics"]
    # Requirement: High recall and low false negative rate (safety prioritized)
    assert bin_metrics["recall"] >= 0.90, f"Recall too low: {bin_metrics['recall']}"
    assert bin_metrics["false_negative_rate"] <= 0.05, f"FNR too high: {bin_metrics['false_negative_rate']}"
    assert bin_metrics["roc_auc"] >= 0.95, f"ROC-AUC too low: {bin_metrics['roc_auc']}"
