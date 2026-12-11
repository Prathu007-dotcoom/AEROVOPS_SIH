"""
tests/test_feature_engineering.py
=================================
Automated unit tests for FeatureEngineer: rolling stats, rate of change,
deviation percentages, Z-scores, and cross-sensor interaction ratios.
"""

import pytest
import pandas as pd
import numpy as np
from ml.feature_engineering import FeatureEngineer


@pytest.fixture
def mock_engine_data():
    np.random.seed(42)
    n = 50
    return pd.DataFrame({
        "RPM": np.random.normal(5000, 50, n),
        "engine_temperature": np.linspace(85, 95, n),
        "oil_pressure": np.random.normal(4.2, 0.1, n),
        "oil_temperature": np.random.normal(92, 1, n),
        "fuel_pressure": np.random.normal(3.1, 0.05, n),
        "fuel_flow": np.random.normal(16.0, 0.4, n),
        "EGT": np.random.normal(720, 10, n),
        "vibration": np.random.normal(0.85, 0.05, n),
        "throttle": np.full(n, 65.0),
        "intake_pressure": np.full(n, 100.0),
        "ambient_temperature": np.full(n, 20.0),
        "ambient_pressure": np.full(n, 101.3),
    })


def test_feature_engineering_baseline_fit(mock_engine_data):
    fe = FeatureEngineer()
    fe.fit_baseline(mock_engine_data)
    
    assert "engine_temperature" in fe.baseline_means
    assert "engine_temperature" in fe.baseline_stds
    assert fe.baseline_stds["engine_temperature"] > 0


def test_feature_engineering_extraction(mock_engine_data):
    fe = FeatureEngineer()
    fe.fit_baseline(mock_engine_data)
    features_df = fe.extract_features(mock_engine_data)
    
    # Check interaction columns exist
    expected_interactions = [
        "temp_vs_rpm",
        "oil_press_vs_rpm",
        "egt_vs_fuel_flow",
        "vibration_vs_rpm",
        "fuel_flow_vs_throttle",
        "temp_vs_load"
    ]
    for col in expected_interactions:
        assert col in features_df.columns, f"Missing interaction feature {col}"
    # Check rolling & derivative features exist
    assert "engine_temperature_roll_mean_5" in features_df.columns
    assert "engine_temperature_roc" in features_df.columns
    assert "engine_temperature_zscore" in features_df.columns
    
    # Check no NaNs or Infs
    assert not features_df.isna().any().any()
    assert not np.isinf(features_df.values).any()


def test_single_record_streaming(mock_engine_data):
    fe = FeatureEngineer()
    fe.fit_baseline(mock_engine_data)
    
    current = mock_engine_data.iloc[-1].to_dict()
    history = mock_engine_data.iloc[-15:-1].to_dict(orient="records")
    
    single_feats = fe.extract_single_record(current, history)
    assert isinstance(single_feats, dict)
    assert "temp_vs_rpm" in single_feats
    assert "engine_temperature_roll_mean_5" in single_feats
