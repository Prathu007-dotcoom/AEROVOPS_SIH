"""
services/early_warning_engine.py
================================
Early Warning & Trend Engine for progressive degradation detection.

Key engineering requirements:
1. Detect gradual degradation before hard thresholds are crossed (e.g. 90 -> 92 -> 95 -> 98 -> 102°C).
2. Trend slope detection via sliding window linear regression.
3. Persistent anomaly debouncing (prevents single-sample noise spikes from triggering false alarms).
4. Continuous Health Score (0 - 100%) and Unified Risk Classification:
   - NORMAL (90 - 100%)
   - EARLY WARNING (75 - 89.9%)
   - HIGH RISK (50 - 74.9%)
   - CRITICAL (< 50%)
"""

import numpy as np
from typing import Dict, List, Any, Tuple
from collections import deque

from data.engine_configs import get_engine_profile, DEFAULT_PROFILE_NAME


class EarlyWarningEngine:
    """
    Evaluates multi-sensor trends, statistical deviations, and persistence windows.
    """

    def __init__(
        self,
        engine_profile_name: str = DEFAULT_PROFILE_NAME,
        history_len: int = 30,
        persistence_threshold: int = 3,
    ):
        self.profile = get_engine_profile(engine_profile_name)
        self.history_len = history_len
        self.persistence_threshold = persistence_threshold

        # Sliding history buffer per sensor
        self.history: Dict[str, deque] = {
            param: deque(maxlen=history_len)
            for param in self.profile["parameters"].keys()
        }
        self.anomaly_streak: int = 0
        self.recent_warnings: List[Dict[str, Any]] = []

    def set_engine_profile(self, profile_name: str):
        self.profile = get_engine_profile(profile_name)
        self.history = {
            param: deque(maxlen=self.history_len)
            for param in self.profile["parameters"].keys()
        }
        self.anomaly_streak = 0

    def calculate_trend_slope(self, values: List[float]) -> float:
        """
        Calculates linear regression slope (rate of change per tick).
        A positive slope indicates an escalating parameter.
        """
        if len(values) < 4:
            return 0.0
        x = np.arange(len(values))
        y = np.array(values)
        # Slope = cov(x, y) / var(x)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        var_x = np.sum((x - x_mean) ** 2)
        if var_x == 0:
            return 0.0
        slope = np.sum((x - x_mean) * (y - y_mean)) / var_x
        return float(slope)

    def process_record(
        self,
        record: Dict[str, float],
        ai_anomaly_flag: bool,
        ai_anomaly_score: float,
        failure_prob: float,
        predicted_failure: str,
    ) -> Dict[str, Any]:
        """
        Processes a single telemetry record and determines risk status, health score, and alerts.
        """
        # 1. Update history buffers
        for param, val in record.items():
            if param in self.history and val is not None:
                self.history[param].append(float(val))

        # 2. Persistence Debounce Filter: Avoid firing alarms on single isolated glitches
        if ai_anomaly_flag or failure_prob > 0.35:
            self.anomaly_streak += 1
        else:
            self.anomaly_streak = max(0, self.anomaly_streak - 1)

        persistent_anomaly = self.anomaly_streak >= self.persistence_threshold

        # 3. Parameter Engineering Checks & Trend Escalation
        trend_alerts = []
        param_penalties = 0.0
        active_violations = []

        params_config = self.profile.get("parameters", {})

        for param, cfg in params_config.items():
            curr_val = record.get(param)
            if curr_val is None:
                continue

            vals = list(self.history[param])
            slope = self.calculate_trend_slope(vals)

            # Gradual rising trend detection before limits breach
            if param in ("engine_temperature", "oil_temperature") and slope > 0.45 and len(vals) >= 5:
                trend_alerts.append({
                    "parameter": param,
                    "type": "RAPID_THERMAL_CLIMB",
                    "severity": "WARNING",
                    "slope": round(slope, 3),
                    "message": f"Escalating thermal slope: {param} rising at +{slope:.2f}°C/sample (currently {curr_val:.1f}°C).",
                })
                param_penalties += 12.0

            elif param == "oil_pressure" and slope < -0.04 and len(vals) >= 5:
                trend_alerts.append({
                    "parameter": param,
                    "type": "OIL_PRESSURE_DROP_TREND",
                    "severity": "WARNING",
                    "slope": round(slope, 3),
                    "message": f"Progressive oil pressure loss: declining at {slope:.3f} bar/sample (currently {curr_val:.2f} bar).",
                })
                param_penalties += 15.0

            elif param == "vibration" and slope > 0.08 and len(vals) >= 5:
                trend_alerts.append({
                    "parameter": param,
                    "type": "VIBRATION_GROWTH_TREND",
                    "severity": "WARNING",
                    "slope": round(slope, 3),
                    "message": f"Dynamic vibration escalation: rising at +{slope:.3f} g/sample (currently {curr_val:.2f} g).",
                })
                param_penalties += 14.0

            # Absolute threshold violations
            crit_high = cfg.get("critical_high")
            crit_low = cfg.get("critical_low")
            warn_high = cfg.get("warning_high")
            warn_low = cfg.get("warning_low")

            if (crit_high is not None and curr_val >= crit_high) or (crit_low is not None and curr_val <= crit_low):
                active_violations.append({
                    "parameter": param,
                    "value": curr_val,
                    "severity": "CRITICAL",
                    "message": f"{param} breached CRITICAL limit ({curr_val:.1f} {cfg['unit']}).",
                })
                param_penalties += 35.0
            elif (warn_high is not None and curr_val >= warn_high) or (warn_low is not None and curr_val <= warn_low):
                active_violations.append({
                    "parameter": param,
                    "value": curr_val,
                    "severity": "WARNING",
                    "message": f"{param} in WARNING zone ({curr_val:.1f} {cfg['unit']}).",
                })
                param_penalties += 15.0

        # 4. Compute Dynamic Health Score (0 - 100%)
        # Combine AI anomaly penalty, ML failure probability, and engineering slope/limit penalties
        ai_penalty = (ai_anomaly_score * 35.0) if persistent_anomaly else (ai_anomaly_score * 10.0)
        ml_penalty = failure_prob * 45.0
        total_penalty = min(95.0, ai_penalty + ml_penalty + param_penalties)
        health_score = max(5.0, round(100.0 - total_penalty, 1))

        # 5. Risk Assessment
        if health_score >= 90.0:
            risk_level = "NORMAL"
        elif health_score >= 75.0:
            risk_level = "EARLY_WARNING"
        elif health_score >= 50.0:
            risk_level = "HIGH_RISK"
        else:
            risk_level = "CRITICAL"

        return {
            "health_score": health_score,
            "risk_level": risk_level,
            "persistent_anomaly": persistent_anomaly,
            "anomaly_streak": self.anomaly_streak,
            "trend_alerts": trend_alerts,
            "active_violations": active_violations,
        }
