"""
ml/evaluate.py
==============
Comprehensive Model Evaluation Report for Early Failure Detection.

Emphasizes Recall and False-Negative Rate (FNR):
Missing an impending failure is catastrophic in aerospace and critical engines.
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
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def evaluate_models(data_path: str = "data/synthetic_engine_data.csv", models_dir: str = "models"):
    print("Loading test data and models...")
    df = pd.read_csv(data_path)

    fe_path = os.path.join(models_dir, "feature_engineer.pkl")
    classifier_path = os.path.join(models_dir, "failure_classifier.pkl")
    anomaly_path = os.path.join(models_dir, "isolation_forest.pkl")

    fe = joblib.load(fe_path)
    classifier_data = joblib.load(classifier_path)
    anomaly_data = joblib.load(anomaly_path)

    X_features = fe.extract_features(df)
    y = df["failure_type"]
    y_binary = (df["target"] == 1).astype(int)

    # Recreate consistent test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y, test_size=0.25, random_state=42, stratify=y
    )
    y_binary_test = (y_test != "NONE").astype(int)

    scaler = classifier_data["scaler"]
    rf_model = classifier_data["rf_model"]
    lr_model = classifier_data["lr_model"]
    feature_names = classifier_data["features"]

    X_test_scaled = scaler.transform(X_test[feature_names])

    # Predictions
    y_pred_rf = rf_model.predict(X_test_scaled)
    y_proba_rf = rf_model.predict_proba(X_test_scaled)
    y_pred_lr = lr_model.predict(X_test_scaled)

    # Binary metrics (Failure vs Healthy)
    classes = list(rf_model.classes_)
    none_idx = classes.index("NONE")
    # P(Failure) = 1 - P(NONE)
    p_failure = 1.0 - y_proba_rf[:, none_idx]
    y_pred_binary = (p_failure >= 0.20).astype(int)  # Safety-biased threshold for high recall

    # Confusion matrix
    cm_binary = confusion_matrix(y_binary_test, y_pred_binary)
    tn, fp, fn, tp = cm_binary.ravel()

    recall = recall_score(y_binary_test, y_pred_binary)
    precision = precision_score(y_binary_test, y_pred_binary)
    f1 = f1_score(y_binary_test, y_pred_binary)
    accuracy = accuracy_score(y_binary_test, y_pred_binary)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    auc = roc_auc_score(y_binary_test, p_failure)

    report = {
        "binary_metrics": {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "false_negative_rate": round(float(fnr), 4),
            "true_positives": int(tp),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "true_negatives": int(tn),
        },
        "multiclass_classification_report": classification_report(y_test, y_pred_rf, output_dict=True),
        "confusion_matrix_classes": classes,
        "confusion_matrix": confusion_matrix(y_test, y_pred_rf, labels=classes).tolist(),
    }

    print("\n" + "=" * 65)
    print("      ENGINE EARLY FAILURE PREDICTION - EVALUATION REPORT")
    print("=" * 65)
    print(f"Total Test Records: {len(X_test)}")
    print(f"Overall Accuracy:   {accuracy * 100:.2f}%")
    print(f"ROC-AUC Score:      {auc:.4f}")
    print("\n-- SAFETY & EARLY WARNING FOCUS METRICS --")
    print(f"Recall (Sensitivity):       {recall * 100:.2f}%  [Target > 95%]")
    print(f"False Negative Rate (FNR):  {fnr * 100:.2f}%  [Must be minimized!]")
    print(f"Precision:                  {precision * 100:.2f}%")
    print(f"F1-Score:                   {f1:.4f}")
    print("\nBinary Confusion Matrix:")
    print(f"  True Healthy (TN): {tn:4d}  |  False Alarm (FP): {fp:4d}")
    print(f"  Missed (FN):       {fn:4d}  |  Detected (TP):   {tp:4d}")
    # Save report to disk
    import json
    eval_file = os.path.join(models_dir, "evaluation_report.json")
    with open(eval_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Evaluation report saved to {eval_file}")

    return report


if __name__ == "__main__":
    evaluate_models()
