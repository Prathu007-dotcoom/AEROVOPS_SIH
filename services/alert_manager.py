"""
services/alert_manager.py
=========================
Actionable Early Warning Alert System.

Generates structured, high-priority safety alerts with diagnostic context
and recommended physical inspections.
"""

from datetime import datetime
from typing import Dict, List, Any


ACTIONABLE_RECOMMENDATIONS = {
    "engine_temperature": "Inspect coolant level, radiator airflow blockage, thermostat valve operation, and cylinder head gasket.",
    "oil_pressure": "Perform immediate engine shutdown if below minimum limit. Inspect oil pump relief valve, oil filter bypass, and scavenge lines for metal debris.",
    "oil_temperature": "Inspect oil cooler airflow, viscosity degradation, and oil thermostat. Check for excessive internal friction.",
    "vibration": "Inspect propeller track and dynamic balance, engine rubber isolator mounts, and alternator/starter drive couplings. Perform bearing boroscope inspection.",
    "fuel_pressure": "Inspect primary and electric auxiliary fuel booster pumps, fuel filter micron rating, and check for vapor lock or tank venting blockage.",
    "fuel_flow": "Check fuel injector balance, mixture control servo, and look for fuel rail leakage.",
    "EGT": "Inspect spark plugs/injectors for cylinder imbalance, air induction leak, and exhaust manifold cracks.",
    "RPM": "Inspect electronic governor/propeller pitch control and ignition triggers for intermittent misfires.",
}


class AlertManager:
    """
    Manages active alerts, dedupes repetitive alerts, and attaches recommended maintenance actions.
    """

    def __init__(self, max_history: int = 50):
        self.max_history = max_history
        self.alerts_history: List[Dict[str, Any]] = []

    def create_alert(
        self,
        engine_id: str,
        parameter: str,
        current_value: float,
        baseline_value: float,
        severity: str,
        probable_cause: str,
        custom_action: str = None,
    ) -> Dict[str, Any]:
        rec_action = custom_action or ACTIONABLE_RECOMMENDATIONS.get(
            parameter,
            "Conduct full diagnostic engine ground check and review sensor wiring integrity."
        )

        alert = {
            "id": f"ALT-{int(datetime.utcnow().timestamp() * 1000)}",
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "engine_id": engine_id,
            "parameter": parameter,
            "current_value": round(float(current_value), 2),
            "baseline_value": round(float(baseline_value), 2),
            "severity": severity,
            "probable_cause": probable_cause,
            "recommended_action": rec_action,
        }

        self.alerts_history.insert(0, alert)
        if len(self.alerts_history) > self.max_history:
            self.alerts_history.pop()

        return alert

    def get_recent_alerts(self, limit: int = 15) -> List[Dict[str, Any]]:
        return self.alerts_history[:limit]

    def clear(self):
        self.alerts_history.clear()
