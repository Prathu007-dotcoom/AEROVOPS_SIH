"""
ml/explainer.py
===============
Explainable AI (XAI) feature attribution for engine early failure prediction.

Provides transparent reasoning for every model prediction:
- Top contributing parameters
- Relative percentage deviation from healthy baseline
- Natural-language diagnostic reasoning explaining trend drivers
"""

from typing import Dict, List, Any


PARAMETER_LABELS = {
    "RPM": "Engine RPM",
    "engine_temperature": "Engine Coolant/Head Temp",
    "oil_pressure": "Oil Pressure",
    "oil_temperature": "Oil Temperature",
    "fuel_pressure": "Fuel Rail Pressure",
    "fuel_flow": "Fuel Consumption Rate",
    "EGT": "Exhaust Gas Temperature",
    "vibration": "Airframe/Engine Vibration",
    "throttle": "Throttle Command",
    "intake_pressure": "Manifold / Boost Pressure",
    "ambient_temperature": "Ambient Air Temperature",
    "ambient_pressure": "Ambient Air Pressure",
}


class EngineExplainer:
    """
    Computes local feature deviations and constructs intuitive engineering explanations.
    """

    def __init__(self, healthy_means: Dict[str, float] = None):
        self.healthy_means = healthy_means or {}

    def explain(self, current_record: Dict[str, float], predicted_failure: str, failure_prob: float) -> Dict[str, Any]:
        contributions = []

        for param, label in PARAMETER_LABELS.items():
            curr_val = current_record.get(param)
            if curr_val is None:
                continue

            base_val = self.healthy_means.get(param, curr_val)
            if abs(base_val) > 1e-4:
                pct_dev = ((curr_val - base_val) / abs(base_val)) * 100.0
            else:
                pct_dev = 0.0

            # Weight deviation by parameter sensitivity
            sensitivity = 1.8 if param in ("oil_pressure", "vibration", "engine_temperature", "fuel_pressure") else 1.0
            score = abs(pct_dev) * sensitivity

            contributions.append({
                "parameter": param,
                "label": label,
                "current_value": round(curr_val, 2),
                "baseline_value": round(base_val, 2),
                "pct_deviation": round(pct_dev, 1),
                "importance_score": round(score, 2),
            })

        # Sort by importance
        contributions.sort(key=lambda x: x["importance_score"], reverse=True)
        top_factors = contributions[:4]

        # Generate contextual reasoning
        reasoning = self._generate_reasoning(predicted_failure, top_factors, failure_prob)

        return {
            "top_contributing_parameters": top_factors,
            "diagnostic_summary": reasoning,
        }

    def _generate_reasoning(self, failure_type: str, top_factors: List[Dict[str, Any]], prob: float) -> str:
        if prob < 0.15 or failure_type in ("NONE", "HEALTHY"):
            return "Engine operation is within normal statistical baselines. No significant multi-sensor degradation detected."

        details = []
        for f in top_factors[:2]:
            sign = "+" if f["pct_deviation"] > 0 else ""
            details.append(f"{f['label']} is {sign}{f['pct_deviation']}% from nominal baseline (measured {f['current_value']})")

        driver_text = " and ".join(details)

        if failure_type == "OVERHEATING":
            return f"Thermal degradation detected: {driver_text}. Trend indicates heat buildup preceding severe cylinder head distortion."
        elif failure_type == "LOW_OIL_PRESSURE":
            return f"Lubrication starvation risk: {driver_text}. Progressive drop threatens hydrodynamic journal bearing film."
        elif failure_type == "FUEL_SYSTEM":
            return f"Fuel delivery abnormality: {driver_text}. Pressure instability or restriction risking lean-mixture burnout."
        elif failure_type == "BEARING_VIBRATION":
            return f"Mechanical vibration signature: {driver_text}. Spectral energy growth suggests bearing race fatigue or mechanical unbalance."
        elif failure_type == "MISFIRE":
            return f"Combustion irregularity: {driver_text}. Thermal and speed oscillations indicate intermittent ignition/combustion loss."
        else:
            return f"Multi-parameter anomaly detected: {driver_text}."
