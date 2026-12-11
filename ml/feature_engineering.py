"""
ml/feature_engineering.py
=========================
Comprehensive feature extraction for Early Engine Failure Detection.

Calculates:
1. Rolling statistical moments (mean, std, min, max) over short and long windows.
2. First-order rate-of-change (slopes / derivatives) for fast trend capture.
3. Cross-sensor interaction features (Temp/RPM, Oil/RPM, EGT/FuelFlow, Vibe/RPM, Fuel/Throttle, Temp/Load).
4. Operating point baseline deviations & Z-scores relative to healthy flight baselines.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any


PRIMARY_SENSORS = [
    "RPM",
    "engine_temperature",
    "oil_pressure",
    "oil_temperature",
    "fuel_pressure",
    "fuel_flow",
    "EGT",
    "vibration",
    "throttle",
    "intake_pressure",
    "ambient_temperature",
    "ambient_pressure",
]


class FeatureEngineer:
    """
    Transforms raw multi-sensor telemetry into rich anomaly and failure prediction features.
    """

    def __init__(self, healthy_baseline: pd.DataFrame = None):
        self.healthy_means: Dict[str, float] = {}
        self.healthy_stds: Dict[str, float] = {}

    @property
    def baseline_means(self) -> Dict[str, float]:
        return self.healthy_means

    @property
    def baseline_stds(self) -> Dict[str, float]:
        return self.healthy_stds

    def __init_state__(self, healthy_baseline: pd.DataFrame = None):
        if healthy_baseline is not None and not healthy_baseline.empty:
            self.fit_baseline(healthy_baseline)

    def fit_baseline(self, df_healthy: pd.DataFrame):
        """Learn statistical baseline from verified healthy operational data."""
        for s in PRIMARY_SENSORS:
            if s in df_healthy.columns:
                self.healthy_means[s] = float(df_healthy[s].mean())
                self.healthy_stds[s] = float(max(df_healthy[s].std(), 1e-4))

    def extract_features(self, df: pd.DataFrame, short_window: int = 5, long_window: int = 15) -> pd.DataFrame:
        """
        Calculates rolling statistics, rate of change, Z-scores, and cross-sensor ratios.
        """
        feats = df[PRIMARY_SENSORS].copy()
        load_col = df["load"] if "load" in df.columns else df["throttle"]

        # 1. Rolling statistics & Rates of change
        col_dict = {s: df[s].copy() for s in PRIMARY_SENSORS if s in df.columns}

        for s in PRIMARY_SENSORS:
            if s in df.columns:
                series = df[s]
                col_dict[f"{s}_roll_mean_{short_window}"] = series.rolling(short_window, min_periods=1).mean()
                col_dict[f"{s}_roll_std_{short_window}"] = series.rolling(short_window, min_periods=1).std().fillna(0.0)
                col_dict[f"{s}_roll_mean_{long_window}"] = series.rolling(long_window, min_periods=1).mean()
                col_dict[f"{s}_roll_max_{short_window}"] = series.rolling(short_window, min_periods=1).max()
                col_dict[f"{s}_roll_min_{short_window}"] = series.rolling(short_window, min_periods=1).min()

                # Rate of change (first difference / trend slope)
                col_dict[f"{s}_roc"] = series.diff().fillna(0.0)

                # Z-score & Percentage deviation from healthy baseline
                base_mean = self.healthy_means.get(s, series.mean())
                base_std = self.healthy_stds.get(s, max(series.std(), 1e-4))
                col_dict[f"{s}_zscore"] = (series - base_mean) / base_std
                col_dict[f"{s}_pct_dev"] = ((series - base_mean) / (abs(base_mean) + 1e-4)) * 100.0

        # 2. Cross-parameter interactions (Physics-informed interaction ratios)
        rpm_safe = df["RPM"].clip(lower=100.0)
        throttle_safe = df["throttle"].clip(lower=1.0)
        fuel_flow_safe = df["fuel_flow"].clip(lower=0.5)
        load_safe = load_col.clip(lower=1.0)

        col_dict["temp_vs_rpm"] = df["engine_temperature"] / rpm_safe
        col_dict["oil_press_vs_rpm"] = df["oil_pressure"] / rpm_safe
        col_dict["egt_vs_fuel_flow"] = df["EGT"] / fuel_flow_safe
        col_dict["vibration_vs_rpm"] = df["vibration"] / (rpm_safe / 1000.0)
        col_dict["fuel_flow_vs_throttle"] = df["fuel_flow"] / throttle_safe
        col_dict["temp_vs_load"] = df["engine_temperature"] / load_safe
        col_dict["oil_temp_vs_engine_temp"] = df["oil_temperature"] / (df["engine_temperature"].clip(lower=10.0))

        feats = pd.DataFrame(col_dict, index=df.index)

        # Clean any remaining infinities or NaNs
        feats = feats.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0.0)
        return feats

    def extract_single_record(self, current: Dict[str, float], recent_history: List[Dict[str, float]]) -> Dict[str, float]:
        """
        Real-time feature extraction for a single streaming record given recent history buffer.
        """
        if not recent_history:
            recent_history = [current]
        else:
            recent_history = recent_history + [current]

        df_hist = pd.DataFrame(recent_history)
        df_feats = self.extract_features(df_hist)
        return df_feats.iloc[-1].to_dict()
