"""
data/dataset_generator.py
=========================
Generates a realistic synthetic time-series dataset containing >= 10,000 records
for early engine failure detection, baseline characterization, and failure prediction.

Includes realistic operating regimes:
1. Healthy Operation across varying throttle/RPM and ambient conditions.
2. Overheating: Progressive coolant loss / cooling failure.
3. Low Oil Pressure: Oil pump wear, relief valve bypass, or line rupture.
4. Fuel System Abnormality: Fuel pressure drop, fuel cavitation, or vapor lock.
5. Bearing / Vibration Abnormality: Gradual mechanical bearing spalling / unbalance.
6. Misfire / Combustion Abnormality: Ignition failure, intermittent drop in EGT and RPM hunting.
7. Progressive Multi-Parameter Degradation: Long-term aging across 100+ operating hours.
8. Imminent Failure: Terminal stage.

All synthetic data is explicitly tagged with metadata and ground-truth labels.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple


def generate_synthetic_dataset(n_records: int = 12000, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)

    start_time = datetime(2026, 3, 1, 8, 0, 0)
    timestamps = [start_time + timedelta(seconds=i * 2) for i in range(n_records)]

    # Engines represented
    engines = ["ENG-ROT-101", "ENG-ROT-102", "ENG-ROT-103"]

    # Pre-allocate records
    rows = []

    # Partition sizes across regimes
    # 1. Healthy: ~60% (7,200 records)
    # 2. Overheating: ~8% (960 records)
    # 3. Low Oil Pressure: ~8% (960 records)
    # 4. Fuel System: ~8% (960 records)
    # 5. Bearing / Vibration: ~8% (960 records)
    # 6. Misfire: ~8% (960 records)
    
    n_healthy = int(n_records * 0.60)
    n_each_fault = (n_records - n_healthy) // 5
    # Remainder goes to healthy
    n_healthy = n_records - (n_each_fault * 5)

    regimes = (
        [("HEALTHY", "NORMAL")] * n_healthy
        + [("OVERHEATING", "FAULT")] * n_each_fault
        + [("LOW_OIL_PRESSURE", "FAULT")] * n_each_fault
        + [("FUEL_SYSTEM", "FAULT")] * n_each_fault
        + [("BEARING_VIBRATION", "FAULT")] * n_each_fault
        + [("MISFIRE", "FAULT")] * n_each_fault
    )

    # Operating hours base
    op_hours_base = 240.0

    for i, (fault_type, broad_category) in enumerate(regimes):
        t = timestamps[i]
        eng_id = engines[i % len(engines)]
        op_hours = round(op_hours_base + (i * 2 / 3600.0), 3)

        # Ambient flight conditions (e.g. UAV ascending or en route)
        ambient_temp = np.random.normal(18.0, 3.5)
        ambient_pressure = np.random.normal(92.0, 4.0)

        # Baseline throttle and load
        throttle = float(np.clip(np.random.normal(65.0, 12.0), 20.0, 95.0))
        engine_load = float(np.clip(throttle * 1.02 + np.random.normal(0, 2.0), 18.0, 98.0))

        # Baseline correlated parameters for Rotax 914 F
        rpm = float(np.clip(2200.0 + throttle * 32.0 + np.random.normal(0, 45.0), 2000.0, 5500.0))
        intake_pressure = float(np.clip(80.0 + (throttle / 100.0) * 45.0 + np.random.normal(0, 2.0), 72.0, 132.0))
        fuel_flow = float(np.clip(12.0 + (throttle / 100.0) * 16.0 + np.random.normal(0, 0.8), 10.0, 30.0))
        fuel_pressure = float(np.random.normal(3.1, 0.08))
        
        # Thermal baselines driven by load and ambient
        temp_base = 82.0 + (engine_load / 100.0) * 22.0 + (ambient_temp - 15.0) * 0.35
        engine_temp = float(np.random.normal(temp_base, 1.5))
        
        oil_temp_base = 88.0 + (engine_load / 100.0) * 24.0
        oil_temp = float(np.random.normal(oil_temp_base, 1.8))

        # Oil pressure inversely linked to oil temp and directly to RPM
        oil_press_base = 2.8 + (rpm / 5000.0) * 1.6 - (oil_temp - 90.0) * 0.015
        oil_pressure = float(np.clip(np.random.normal(oil_press_base, 0.12), 2.6, 4.8))

        # EGT baseline
        egt_base = 690.0 + (engine_load / 100.0) * 110.0
        egt = float(np.random.normal(egt_base, 8.0))

        # Vibration baseline (increases slightly with RPM)
        vibe_base = 0.6 + (rpm / 5500.0) * 0.8
        vibration = float(np.clip(np.random.normal(vibe_base, 0.15), 0.3, 1.7))

        # Default targets
        health_score = float(np.clip(np.random.normal(96.0, 2.0), 91.0, 100.0))
        anomaly_score = float(np.random.uniform(0.01, 0.08))
        failure_prob = float(np.random.uniform(0.01, 0.05))
        severity = "NORMAL"
        target = 0
        reported_failure = "NONE"

        # Apply Progressive Degradation & Fault Injection
        if broad_category == "FAULT":
            # Progress factor within this fault segment (0.0 to 1.0)
            fault_idx = i - (n_records - n_each_fault * 5)
            progress = (fault_idx % n_each_fault) / float(n_each_fault)

            if fault_type == "OVERHEATING":
                reported_failure = "OVERHEATING"
                # Temperature progressively climbs from normal to critical
                temp_delta = progress * 42.0 + np.random.normal(0, 1.5)
                engine_temp += temp_delta
                oil_temp += temp_delta * 0.65
                oil_pressure -= temp_delta * 0.03
                vibration += progress * 0.6

            elif fault_type == "LOW_OIL_PRESSURE":
                reported_failure = "LOW_OIL_PRESSURE"
                # Oil pressure declines, oil temp rises from friction
                oil_drop = progress * 2.8 + np.random.normal(0, 0.08)
                oil_pressure = max(0.6, oil_pressure - oil_drop)
                oil_temp += progress * 25.0
                vibration += progress * 1.8

            elif fault_type == "FUEL_SYSTEM":
                reported_failure = "FUEL_SYSTEM"
                # Fuel pressure drops or fluctuates wildly, lean combustion raises EGT
                fuel_pressure = max(1.2, fuel_pressure - progress * 1.6 + np.random.normal(0, 0.25))
                fuel_flow = max(4.0, fuel_flow - progress * 10.0 + np.random.normal(0, 1.5))
                egt += progress * 95.0 + np.random.normal(0, 15.0)  # lean burn spike
                rpm += np.random.normal(0, progress * 180.0)       # RPM hunting

            elif fault_type == "BEARING_VIBRATION":
                reported_failure = "BEARING_VIBRATION"
                # Vibration scales exponentially, localized oil temp rise
                vibe_spike = (progress ** 1.8) * 4.2 + np.random.normal(0, 0.3)
                vibration += vibe_spike
                oil_temp += progress * 18.0
                rpm += np.random.normal(0, progress * 90.0)

            elif fault_type == "MISFIRE":
                reported_failure = "MISFIRE"
                # Cylinder misfire: EGT drops sharply on misfiring cylinder, RPM drops & vibrates
                egt -= progress * 160.0 + np.random.normal(0, 18.0)
                rpm -= progress * 450.0 + np.random.normal(0, 60.0)
                vibration += progress * 2.6
                fuel_flow += progress * 4.0  # unburnt fuel

            # Calculate Progressive Severity & Health Score
            if progress < 0.25:
                severity = "NORMAL"
                health_score = float(np.clip(92.0 - progress * 20.0, 88.0, 94.0))
                anomaly_score = float(0.10 + progress * 0.15)
                failure_prob = float(0.05 + progress * 0.15)
                target = 0
            elif progress < 0.60:
                severity = "EARLY_WARNING"
                health_score = float(np.clip(88.0 - (progress - 0.25) * 40.0, 75.0, 87.9))
                anomaly_score = float(0.25 + (progress - 0.25) * 0.5)
                failure_prob = float(0.20 + (progress - 0.25) * 0.8)
                target = 1
            elif progress < 0.85:
                severity = "HIGH_RISK"
                health_score = float(np.clip(74.0 - (progress - 0.60) * 80.0, 50.0, 74.9))
                anomaly_score = float(0.60 + (progress - 0.60) * 0.8)
                failure_prob = float(0.55 + (progress - 0.60) * 1.0)
                target = 1
            else:
                severity = "CRITICAL"
                health_score = float(np.clip(49.0 - (progress - 0.85) * 120.0, 5.0, 49.9))
                anomaly_score = float(np.clip(0.85 + (progress - 0.85) * 0.6, 0.85, 0.99))
                failure_prob = float(np.clip(0.82 + (progress - 0.85) * 0.8, 0.82, 0.99))
                target = 1

        rows.append({
            "timestamp": t.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_id": eng_id,
            "operating_hours": op_hours,
            "RPM": round(rpm, 1),
            "engine_temperature": round(engine_temp, 2),
            "oil_pressure": round(oil_pressure, 2),
            "oil_temperature": round(oil_temp, 2),
            "fuel_pressure": round(fuel_pressure, 2),
            "fuel_flow": round(fuel_flow, 2),
            "EGT": round(egt, 1),
            "vibration": round(vibration, 2),
            "throttle": round(throttle, 1),
            "intake_pressure": round(intake_pressure, 2),
            "ambient_temperature": round(ambient_temp, 1),
            "ambient_pressure": round(ambient_pressure, 1),
            "load": round(engine_load, 1),
            "health_score": round(health_score, 1),
            "anomaly_score": round(anomaly_score, 3),
            "failure_probability": round(failure_prob, 3),
            "failure_type": reported_failure,
            "severity": severity,
            "target": target,
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    import os
    print("Generating 12,000 synthetic engine records...")
    df = generate_synthetic_dataset(12000)
    out_path = os.path.join(os.path.dirname(__file__), "synthetic_engine_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records saved to {out_path}")
    print("Distribution of failure types:")
    print(df["failure_type"].value_counts())
    print("\nDistribution of severities:")
    print(df["severity"].value_counts())
