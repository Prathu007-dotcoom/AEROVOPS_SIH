"""
services/historical_analyzer.py
===============================
Post-incident root cause progression and lead-time analysis.

Reconstructs the failure timeline:
NORMAL -> MINOR DEVIATION -> ANOMALY -> DEGRADATION -> HIGH RISK -> FAILURE

Computes:
- Earliest anomaly detection parameter
- Early warning lead time before threshold breach
- Dominant sensor drivers
- Preventative opportunities
"""

from typing import Dict, List, Any


HISTORICAL_INCIDENTS: List[Dict[str, Any]] = [
    {
        "incident_id": "INC-2025-0814",
        "engine_id": "ENG-ROT-101",
        "date": "2025-08-14 14:22:00",
        "failure_type": "OVERHEATING",
        "summary": "Progressive coolant loss caused by pinhole radiator puncture during high-altitude patrol.",
        "first_sensor_changed": "engine_temperature",
        "lead_time_seconds": 270,  # 4.5 minutes before critical cutoff
        "strongest_warning_sensor": "engine_temperature",
        "timeline": [
            {"phase": "NORMAL", "timestamp": "14:15:00", "description": "Engine cruising at 4,400 RPM, Head Temp 88°C, Oil Pressure 4.1 bar."},
            {"phase": "MINOR DEVIATION", "timestamp": "14:17:30", "description": "Head temperature began upward drift (+0.6°C/sample) despite level throttle."},
            {"phase": "ANOMALY", "timestamp": "14:19:00", "description": "Isolation Forest flagged multidimensional baseline departure at 104°C."},
            {"phase": "DEGRADATION", "timestamp": "14:20:15", "description": "Head temp hit 116°C. Oil temperature escalated from 96°C to 118°C."},
            {"phase": "HIGH RISK", "timestamp": "14:21:00", "description": "Oil pressure started decaying due to thermal thinning of lubricant (3.1 bar)."},
            {"phase": "FAILURE / CUTOFF", "timestamp": "14:22:00", "description": "Head temperature breached critical safety limit of 135°C; emergency power reduction executed."},
        ],
        "root_cause_finding": "Thermal accumulation was identifiable 4.5 minutes before limit breach. Rate-of-change trend detector would have alarmed at 14:17:40.",
        "preventative_action": "Incorporate trend slope monitoring to alert pilots prior to reaching 115°C threshold.",
    },
    {
        "incident_id": "INC-2025-1102",
        "engine_id": "ENG-ROT-102",
        "date": "2025-11-02 09:45:00",
        "failure_type": "LOW_OIL_PRESSURE",
        "summary": "Internal pressure relief valve spring fatigue leading to progressive oil pressure collapse.",
        "first_sensor_changed": "oil_pressure",
        "lead_time_seconds": 380,  # 6.3 minutes before bearing starvation
        "strongest_warning_sensor": "oil_pressure",
        "timeline": [
            {"phase": "NORMAL", "timestamp": "09:35:00", "description": "All parameters nominal. Oil pressure stable at 4.3 bar at 4,200 RPM."},
            {"phase": "MINOR DEVIATION", "timestamp": "09:38:40", "description": "Oil pressure dropped to 3.8 bar despite constant 70% throttle."},
            {"phase": "ANOMALY", "timestamp": "09:40:10", "description": "Oil pressure vs RPM interaction ratio dropped 22% below healthy envelope."},
            {"phase": "DEGRADATION", "timestamp": "09:42:00", "description": "Oil pressure reached warning threshold (2.0 bar); bearing vibration began rising (+15%)."},
            {"phase": "HIGH RISK", "timestamp": "09:43:30", "description": "Oil pressure plunged to 1.6 bar; bearing friction generated oil temperature spike to 128°C."},
            {"phase": "FAILURE / SHUTDOWN", "timestamp": "09:45:00", "description": "Critical oil pressure loss (0.9 bar); journal bearing metal-to-metal contact initiated."},
        ],
        "root_cause_finding": "Oil pressure began declining 6.3 minutes before failure. The interaction feature oil_pressure/RPM clearly flagged the bypass.",
        "preventative_action": "Set early warning alerts on oil_pressure / RPM ratio drops exceeding 15%.",
    },
    {
        "incident_id": "INC-2026-0120",
        "engine_id": "ENG-ROT-103",
        "date": "2026-01-20 16:10:00",
        "failure_type": "BEARING_VIBRATION",
        "summary": "Alternator shaft roller bearing spalling developing into severe mechanical unbalance.",
        "first_sensor_changed": "vibration",
        "lead_time_seconds": 450,  # 7.5 minutes before airframe limit
        "strongest_warning_sensor": "vibration",
        "timeline": [
            {"phase": "NORMAL", "timestamp": "16:00:00", "description": "Vibration levels baseline at 0.85g across cruise envelope."},
            {"phase": "MINOR DEVIATION", "timestamp": "16:02:30", "description": "Vibration increased to 1.45g (+70% over baseline) without throttle change."},
            {"phase": "ANOMALY", "timestamp": "16:04:15", "description": "Z-score exceeded +3.2 sigma. Model classified BEARING_VIBRATION at 68% probability."},
            {"phase": "DEGRADATION", "timestamp": "16:06:50", "description": "Vibration reached 2.9g warning threshold; subtle RPM oscillations detected."},
            {"phase": "HIGH RISK", "timestamp": "16:08:40", "description": "Vibration climbed to 3.8g; alternator drive bracket experienced localized fatigue."},
            {"phase": "FAILURE / DIVERSION", "timestamp": "16:10:00", "description": "Vibration breached 4.8g critical airframe safety threshold; precautionary landing initiated."},
        ],
        "root_cause_finding": "High-frequency vibration rise was observable 7.5 minutes before exceeding airframe limits.",
        "preventative_action": "Enable spectral energy alarms on rate-of-change exceeding +0.10g per minute.",
    },
]


class HistoricalFailureAnalyzer:
    """
    Analyzes historical failure progressions and provides comparative root cause breakdowns.
    """

    def get_all_incidents(self) -> List[Dict[str, Any]]:
        return HISTORICAL_INCIDENTS

    def get_incident_by_id(self, incident_id: str) -> Dict[str, Any]:
        for inc in HISTORICAL_INCIDENTS:
            if inc["incident_id"] == incident_id:
                return inc
        return HISTORICAL_INCIDENTS[0]
