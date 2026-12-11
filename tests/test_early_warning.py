"""
tests/test_early_warning.py
===========================
Automated unit tests for Early Warning Engine:
- Trend slope detection (e.g. 90 -> 92 -> 95 -> 98 -> 102°C)
- Persistence debouncing against isolated noisy spikes
- Continuous health score decay and risk classifications
"""

import pytest
from services.early_warning_engine import EarlyWarningEngine
from data.engine_configs import DEFAULT_PROFILE_NAME


def test_linear_trend_slope_calculation():
    ew = EarlyWarningEngine()
    # Perfect linear rise: 90 -> 92 -> 94 -> 96 -> 98
    rising_vals = [90.0, 92.0, 94.0, 96.0, 98.0]
    slope = ew.calculate_trend_slope(rising_vals)
    assert abs(slope - 2.0) < 1e-4

    # Flat line
    flat_vals = [90.0, 90.0, 90.0, 90.0, 90.0]
    assert ew.calculate_trend_slope(flat_vals) == 0.0

    # Declining slope
    declining_vals = [4.5, 4.2, 3.9, 3.6, 3.3]
    slope_dec = ew.calculate_trend_slope(declining_vals)
    assert slope_dec < 0


def test_gradual_overheating_early_warning_trend():
    ew = EarlyWarningEngine(engine_profile_name=DEFAULT_PROFILE_NAME, persistence_threshold=3)
    
    # Simulate gradual temperature climb: 90 -> 92 -> 95 -> 98 -> 102°C (before critical 135°C)
    temperatures = [90.0, 92.0, 95.0, 98.0, 102.0]
    results = []
    
    for t in temperatures:
        record = {
            "RPM": 5000.0,
            "engine_temperature": t,
            "oil_pressure": 4.2,
            "oil_temperature": 95.0,
            "fuel_pressure": 3.1,
            "fuel_flow": 18.0,
            "EGT": 740.0,
            "vibration": 0.9,
            "throttle": 65.0,
            "intake_pressure": 102.0,
        }
        res = ew.process_record(
            record=record,
            ai_anomaly_flag=False,
            ai_anomaly_score=0.1,
            failure_prob=0.1,
            predicted_failure="NONE"
        )
        results.append(res)
    
    final_res = results[-1]
    # Trend detector should flag rapid thermal climb
    assert len(final_res["trend_alerts"]) > 0
    assert any(a["parameter"] == "engine_temperature" for a in final_res["trend_alerts"])
    # Health score should be degraded from 100%
    assert final_res["health_score"] < 95.0


def test_persistence_debounce_filter():
    ew = EarlyWarningEngine(persistence_threshold=3)
    
    # Single sample anomaly spike (e.g. electrical noise)
    record = {
        "RPM": 5000.0,
        "engine_temperature": 90.0,
        "oil_pressure": 4.2,
        "oil_temperature": 95.0,
        "fuel_pressure": 3.1,
        "fuel_flow": 18.0,
        "EGT": 740.0,
        "vibration": 0.9,
    }
    
    res1 = ew.process_record(record, ai_anomaly_flag=True, ai_anomaly_score=0.8, failure_prob=0.6, predicted_failure="OVERHEATING")
    assert res1["persistent_anomaly"] is False, "Single spike must not trigger persistent anomaly alarm"
    assert res1["anomaly_streak"] == 1

    # Return to normal on next sample -> streak decays
    res2 = ew.process_record(record, ai_anomaly_flag=False, ai_anomaly_score=0.1, failure_prob=0.05, predicted_failure="NONE")
    assert res2["persistent_anomaly"] is False
    assert res2["anomaly_streak"] == 0
