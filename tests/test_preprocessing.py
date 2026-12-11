"""
tests/test_preprocessing.py
===========================
Automated unit tests for data quality validation, dropout detection,
missing values handling, and noise filtering.
"""

import pytest
import pandas as pd
import numpy as np
from ml.preprocessing import DataQualityValidator


@pytest.fixture
def sample_telemetry_df():
    data = {
        "timestamp": ["2026-03-09 10:00:00", "2026-03-09 10:00:01", "2026-03-09 10:00:02"],
        "RPM": [5200.0, 5210.0, 5195.0],
        "engine_temperature": [92.0, 92.2, 92.5],
        "oil_pressure": [4.2, 4.21, 4.19],
        "oil_temperature": [95.0, 95.1, 95.3],
        "fuel_pressure": [3.1, 3.12, 3.09],
        "fuel_flow": [18.5, 18.6, 18.4],
        "EGT": [740.0, 742.0, 739.0],
        "vibration": [0.9, 0.92, 0.89],
        "throttle": [65.0, 65.0, 65.0],
        "intake_pressure": [105.0, 105.1, 104.9],
        "ambient_temperature": [22.0, 22.0, 22.0],
        "ambient_pressure": [101.3, 101.3, 101.3],
    }
    return pd.DataFrame(data)


def test_validator_clean_data(sample_telemetry_df):
    validator = DataQualityValidator()
    report = validator.validate_dataframe(sample_telemetry_df)
    assert report["is_valid"] is True
    assert report["missing_count"] == 0
    assert report["dropout_columns"] == []


def test_validator_missing_values(sample_telemetry_df):
    validator = DataQualityValidator()
    df_missing = sample_telemetry_df.copy()
    df_missing.loc[1, "oil_pressure"] = np.nan
    
    report = validator.validate_dataframe(df_missing)
    assert report["missing_count"] > 0
    
    # Cleaning test
    cleaned = validator.clean_dataframe(df_missing)
    assert not cleaned["oil_pressure"].isna().any()


def test_validator_dropout_flatline():
    validator = DataQualityValidator()
    # 25 identical readings = flatline sensor dropout
    df_dropout = pd.DataFrame({
        "timestamp": [f"10:00:{i:02d}" for i in range(25)],
        "RPM": [5000.0] * 25,
        "engine_temperature": [90.0] * 25,
        "oil_pressure": [0.0] * 25,  # dead sensor
        "oil_temperature": [95.0] * 25,
        "fuel_pressure": [3.0] * 25,
        "fuel_flow": [15.0] * 25,
        "EGT": [700.0] * 25,
        "vibration": [0.5] * 25,
        "throttle": [60.0] * 25,
        "intake_pressure": [100.0] * 25,
        "ambient_temperature": [20.0] * 25,
        "ambient_pressure": [101.0] * 25,
    })
    report = validator.validate_dataframe(df_dropout)
    assert "oil_pressure" in report["dropout_columns"] or report["has_flatline"] is True
