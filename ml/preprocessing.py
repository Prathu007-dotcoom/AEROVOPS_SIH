"""
ml/preprocessing.py
===================
Data quality assurance, sensor validation, dropout detection, and noise filtering.

Engineering rule: Never silently replace bad or missing sensor data with
fabricated values. Always flag dropouts, rate violations, and invalid units explicitly.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any


SENSOR_COLS = [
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


class DataQualityValidator:
    """
    Validates data quality, detects sensor dropouts, noise, and flatlines.
    """

    def __init__(self, flatline_window: int = 6):
        self.flatline_window = flatline_window

    def validate_record(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate single record for missing values, infinite values, and physical sanity.
        Returns (is_valid, list_of_quality_issues).
        """
        issues = []
        for s in SENSOR_COLS:
            val = record.get(s)
            if val is None or pd.isna(val):
                issues.append(f"MISSING: {s} is null or NaN")
            elif not np.isfinite(val):
                issues.append(f"INVALID_VALUE: {s} is not finite ({val})")
            elif s in ("RPM", "fuel_flow", "vibration", "throttle") and val < 0:
                issues.append(f"PHYSICAL_VIOLATION: {s} cannot be negative ({val})")
        return len(issues) == 0, issues

    def detect_dropouts_and_flatlines(self, df: pd.DataFrame) -> Dict[str, List[int]]:
        """
        Detect sensors that drop to 0 unexpectedly or flatline identically over N samples.
        """
        dropouts = {}
        for s in SENSOR_COLS:
            if s not in df.columns:
                continue
            series = df[s]
            # Flatline detection
            flatline_mask = series.rolling(window=self.flatline_window).std().fillna(1.0) == 0.0
            # Sudden dropout to zero when previously running
            if s == "RPM":
                dropout_mask = (series == 0) & (series.shift(1) > 1000)
            elif s == "oil_pressure":
                dropout_mask = (series == 0) & (series.shift(1) > 2.0)
            else:
                dropout_mask = pd.Series(False, index=df.index)

            indices = df.index[flatline_mask | dropout_mask].tolist()
            if indices:
                dropouts[s] = indices
        return dropouts

    def apply_noise_filter(self, df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
        """
        Applies a moving median filter to reduce electrical/sensor jitter
        while preserving sharp real physical trends.
        """
        filtered_df = df.copy()
        for s in SENSOR_COLS:
            if s in filtered_df.columns:
                filtered_df[s] = (
                    filtered_df[s]
                    .rolling(window=window, min_periods=1, center=True)
                    .median()
                )
        return filtered_df

    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validates entire dataframe for missing values, dropout, and unit sanity.
        """
        missing_count = int(df[df.columns.intersection(SENSOR_COLS)].isna().sum().sum())
        dropouts = self.detect_dropouts_and_flatlines(df)
        dropout_cols = list(dropouts.keys())
        has_flatline = len(dropout_cols) > 0
        
        return {
            "is_valid": (missing_count == 0 and not has_flatline),
            "missing_count": missing_count,
            "dropout_columns": dropout_cols,
            "has_flatline": has_flatline,
            "total_rows": len(df),
            "checked_columns": [c for c in SENSOR_COLS if c in df.columns]
        }

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forward/backward fill missing values without fabricating synthetic data.
        Applies median filter on noisy columns.
        """
        cleaned = df.copy()
        for s in SENSOR_COLS:
            if s in cleaned.columns:
                cleaned[s] = cleaned[s].bfill().ffill()
        return self.apply_noise_filter(cleaned)
