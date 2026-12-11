"""
Frontend/early_warning_dashboard.py
===================================
Comprehensive AI-based Early Engine Failure Detection & Prediction Dashboard.
Features:
- Live 12-Sensor Telemetry Cockpit
- Real-time Health Scoring & Risk Badges (NORMAL, EARLY WARNING, HIGH RISK, CRITICAL)
- Configurable Engine Limits (Rotax 914 F, HFE-180, Lycoming O-360)
- Trend & Rate-of-Change Slope Detectors
- Dynamic Failure Injection Simulation Deck (Overheating, Low Oil Pressure, Fuel, Bearing, Misfire)
- Explainable AI (XAI) Feature Attribution & Diagnostic Reasoning
- Actionable Aerospace Maintenance Alert Stream
- Historical Failure Timeline Progression Forensic Drilldown
- ML Validation Metrics (High Recall & Low False Negative Rate)
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Resolve project path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.engine_configs import ENGINE_PROFILES, DEFAULT_PROFILE_NAME, get_engine_profile
from ml.feature_engineering import FeatureEngineer
from ml.anomaly_detector import EngineAnomalyDetector
from ml.failure_classifier import EngineFailureClassifier
from ml.explainer import EngineExplainer
from services.early_warning_engine import EarlyWarningEngine
from services.simulator import EngineSimulator
from services.alert_manager import AlertManager
from services.historical_analyzer import HistoricalFailureAnalyzer


# --- Styling Helper for Satoshi Typography & Cyber Theme ---
SATOSHI_CSS = """
<style>
@import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,600,700,900&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Satoshi', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.engine-title {
    font-family: 'Satoshi', sans-serif !important;
    font-weight: 900 !important;
    letter-spacing: -0.5px;
    font-size: 2.1rem;
    color: #f8fafc;
    margin-bottom: 2px;
}

.engine-subtitle {
    font-family: 'Satoshi', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.95rem;
    color: #94a3b8;
    margin-top: 0;
    margin-bottom: 18px;
}

.metric-card {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(30, 41, 59, 0.7) 100%);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px -4px rgba(0, 0, 0, 0.45);
}

.metric-label {
    font-family: 'Satoshi', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #94a3b8;
}

.metric-value {
    font-family: 'Satoshi', sans-serif !important;
    font-weight: 900 !important;
    font-size: 1.8rem;
    color: #f1f5f9;
    margin-top: 4px;
}

.badge-risk-normal {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid #10b981;
    color: #34d399;
    padding: 6px 16px;
    border-radius: 9999px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    display: inline-block;
}

.badge-risk-warning {
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid #f59e0b;
    color: #fbbf24;
    padding: 6px 16px;
    border-radius: 9999px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    display: inline-block;
}

.badge-risk-high {
    background: rgba(249, 115, 22, 0.15);
    border: 1px solid #f97316;
    color: #fb923c;
    padding: 6px 16px;
    border-radius: 9999px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    display: inline-block;
}

.badge-risk-critical {
    background: rgba(239, 68, 68, 0.18);
    border: 1px solid #ef4444;
    color: #f87171;
    padding: 6px 16px;
    border-radius: 9999px;
    font-weight: 900;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    display: inline-block;
    animation: pulse 1.5s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}

.sensor-box {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

.sensor-box:hover {
    border-color: rgba(56, 189, 248, 0.45);
}

.sensor-name {
    font-weight: 600;
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.sensor-val {
    font-weight: 700;
    font-size: 1.35rem;
    color: #38bdf8;
    margin-top: 2px;
}

.sensor-unit {
    font-size: 0.8rem;
    color: #64748b;
    margin-left: 4px;
    font-weight: 500;
}

.sensor-sub {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 4px;
}

.alert-card-crit {
    border-left: 4px solid #ef4444;
    background: rgba(239, 68, 68, 0.08);
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin-bottom: 10px;
}

.alert-card-warn {
    border-left: 4px solid #f59e0b;
    background: rgba(245, 158, 11, 0.08);
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin-bottom: 10px;
}

.timeline-step {
    border-left: 2px solid #38bdf8;
    padding-left: 14px;
    padding-bottom: 12px;
    position: relative;
}

.timeline-bullet {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #38bdf8;
    position: absolute;
    left: -6px;
    top: 4px;
}
</style>
"""


@st.cache_resource
def load_ew_system_services():
    """Initializes and caches ML models, feature engineering, and services."""
    models_dir = PROJECT_ROOT / "models"
    
    fe = FeatureEngineer()
    ad = EngineAnomalyDetector()
    fc = EngineFailureClassifier()
    
    # Load pretrained models if existing
    import joblib
    if (models_dir / "isolation_forest.pkl").exists():
        ad.load(str(models_dir / "isolation_forest.pkl"))
    if (models_dir / "failure_classifier.pkl").exists():
        fc.load(str(models_dir / "failure_classifier.pkl"))
    if (models_dir / "feature_engineer.pkl").exists():
        fe = joblib.load(str(models_dir / "feature_engineer.pkl"))
    
    return {
        "fe": fe,
        "ad": ad,
        "fc": fc,
        "historical": HistoricalFailureAnalyzer(),
    }


def init_dashboard_state():
    """Initializes persistent simulation and early-warning session variables."""
    if "ew_profile_name" not in st.session_state:
        st.session_state["ew_profile_name"] = DEFAULT_PROFILE_NAME
    
    if "ew_simulator" not in st.session_state:
        st.session_state["ew_simulator"] = EngineSimulator(engine_id="UAV-ROT-914F", tick_rate_sec=1.0)
    
    if "ew_engine" not in st.session_state:
        st.session_state["ew_engine"] = EarlyWarningEngine(engine_profile_name=st.session_state["ew_profile_name"])
    
    if "ew_alert_manager" not in st.session_state:
        st.session_state["ew_alert_manager"] = AlertManager(max_history=50)
    
    if "ew_history" not in st.session_state:
        st.session_state["ew_history"] = []
    
    if "ew_sim_running" not in st.session_state:
        st.session_state["ew_sim_running"] = False


def execute_sim_step():
    """Advances simulation by 1 step and performs complete AI & Early Warning inference."""
    services = load_ew_system_services()
    fe = services["fe"]
    ad = services["ad"]
    fc = services["fc"]
    
    sim = st.session_state["ew_simulator"]
    ew = st.session_state["ew_engine"]
    am = st.session_state["ew_alert_manager"]
    profile = get_engine_profile(st.session_state["ew_profile_name"])
    
    # Baseline means for explainer
    baseline_means = {k: v.get("nominal_min", 0.0) * 0.5 + v.get("nominal_max", 0.0) * 0.5 
                      for k, v in profile["parameters"].items()}
    explainer = EngineExplainer(healthy_means=baseline_means)
    
    # 1. Physics Step
    raw_packet = sim.step()
    
    # 2. Extract Features using recent window
    recent_raw = [r["sensor_data"] for r in st.session_state["ew_history"][-30:]]
    features = fe.extract_single_record(raw_packet, recent_raw)
    
    # 3. AI Anomaly Detection
    is_anomaly, anomaly_score = ad.predict_single(features)
    
    # 4. Failure Mode Classification
    clf_result = fc.predict_single(features)
    pred_failure = clf_result.get("predicted_failure", "NONE")
    fail_prob = clf_result.get("failure_probability", 0.0)
    
    # 5. Early Warning & Trend Engine
    ew_result = ew.process_record(
        record=raw_packet,
        ai_anomaly_flag=is_anomaly,
        ai_anomaly_score=anomaly_score,
        failure_prob=fail_prob,
        predicted_failure=pred_failure
    )
    
    # 6. Explainable AI Feature Attribution
    xai_data = explainer.explain(
        current_record=raw_packet,
        predicted_failure=pred_failure,
        failure_prob=fail_prob
    )
    
    # 7. Check Alerts
    for t_alert in ew_result.get("trend_alerts", []):
        am.create_alert(
            engine_id=sim.engine_id,
            parameter=t_alert["parameter"],
            current_value=raw_packet.get(t_alert["parameter"], 0.0),
            baseline_value=baseline_means.get(t_alert["parameter"], 0.0),
            severity=t_alert["severity"],
            probable_cause=t_alert["message"],
        )
    for v_alert in ew_result.get("active_violations", []):
        am.create_alert(
            engine_id=sim.engine_id,
            parameter=v_alert["parameter"],
            current_value=v_alert["value"],
            baseline_value=baseline_means.get(v_alert["parameter"], 0.0),
            severity=v_alert["severity"],
            probable_cause=v_alert["message"],
        )
    
    record = {
        "timestamp": datetime.utcnow().strftime("%H:%M:%S"),
        "step": sim.step_count,
        "sensor_data": raw_packet,
        "analysis": {
            "health_score": ew_result["health_score"],
            "risk_level": ew_result["risk_level"],
            "is_anomaly": is_anomaly,
            "anomaly_score": round(float(anomaly_score), 4),
            "predicted_failure": pred_failure,
            "failure_probability": round(float(fail_prob), 4),
            "class_probabilities": clf_result.get("class_probabilities", {}),
            "trend_alerts": ew_result["trend_alerts"],
            "active_violations": ew_result["active_violations"],
            "xai": xai_data,
        }
    }
    
    st.session_state["ew_history"].append(record)
    if len(st.session_state["ew_history"]) > 300:
        st.session_state["ew_history"].pop(0)
    
    return record


def render_early_warning_dashboard():
    """Renders the complete Early Engine Failure Detection and Prediction System UI."""
    st.markdown(SATOSHI_CSS, unsafe_allow_html=True)
    init_dashboard_state()
    services = load_ew_system_services()
    
    # Header Banner
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 20px; border-bottom: 1px solid rgba(148,163,184,0.15); padding-bottom: 12px;">
        <div>
            <h1 class="engine-title">⚡ AI Early Engine Failure Detection & Prediction</h1>
            <p class="engine-subtitle">Multivariate trend degradation detection, early warning prognostics, and XAI root-cause attribution</p>
        </div>
        <div style="text-align: right;">
            <span style="font-size:0.75rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Decision-Support System</span><br>
            <span style="color:#38bdf8; font-weight:700; font-size:0.9rem;">v2.0 PROGNOSTICS SUITE</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # -------------------------------------------------------------
    # TOP CONFIGURATION BAR: Engine Profile Selection & Limits
    # -------------------------------------------------------------
    top_c1, top_c2, top_c3, top_c4 = st.columns([3, 2, 2, 2])
    
    with top_c1:
        profile_keys = list(ENGINE_PROFILES.keys())
        selected_prof = st.selectbox(
            "⚙️ Active Engine Specification Profile:",
            profile_keys,
            index=profile_keys.index(st.session_state["ew_profile_name"]) if st.session_state["ew_profile_name"] in profile_keys else 0,
            key="sb_engine_profile"
        )
        if selected_prof != st.session_state["ew_profile_name"]:
            st.session_state["ew_profile_name"] = selected_prof
            st.session_state["ew_engine"].set_engine_profile(selected_prof)
            st.rerun()

    profile = get_engine_profile(st.session_state["ew_profile_name"])
    
    with top_c2:
        st.markdown(f"**Engine Architecture:** `{profile.get('engine_type', 'Aviation Piston')}`")
        st.markdown(f"**Rated Power:** `{profile.get('rated_power_hp', 115)} HP`")
    
    with top_c3:
        st.markdown(f"**Operating RPM Envelope:** `{profile.get('idle_rpm', 1400)} – {profile.get('max_rpm', 5800)} RPM`")
        st.caption("Engine limits configured per manufacturer specs (Not universal)")

    with top_c4:
        st.markdown("""
        <div style="background: rgba(56,189,248,0.08); border: 1px dashed rgba(56,189,248,0.3); border-radius: 8px; padding: 6px 10px; font-size: 0.72rem; color: #94a3b8;">
            <b style="color:#38bdf8;">⚠️ SAFETY NOTE:</b> Prototype decision-support system. Synthetic dataset demo. Suggests physical inspection.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Make sure we have at least 1 record to display
    if not st.session_state["ew_history"]:
        execute_sim_step()

    latest_record = st.session_state["ew_history"][-1]
    sensors = latest_record["sensor_data"]
    analysis = latest_record["analysis"]
    sim = st.session_state["ew_simulator"]
    
    # -------------------------------------------------------------
    # SECTION 1: ENGINE STATUS & RISK GAUGES
    # -------------------------------------------------------------
    st.markdown("### 1. ENGINE STATUS & HEALTH MONITOR")
    stat_c1, stat_c2, stat_c3, stat_c4 = st.columns(4)

    health_score = analysis.get("health_score", 100.0)
    risk_level = analysis.get("risk_level", "NORMAL")
    fail_prob = analysis.get("failure_probability", 0.0)
    pred_failure = analysis.get("predicted_failure", "NONE")

    with stat_c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">System Health Score</div>
            <div class="metric-value" style="color: {'#34d399' if health_score >= 80 else '#fbbf24' if health_score >= 60 else '#f87171'};">
                {health_score:.1f}%
            </div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">
                Trend slope & statistical degradation score
            </div>
        </div>
        """, unsafe_allow_html=True)

    with stat_c2:
        risk_badge_cls = {
            "NORMAL": "badge-risk-normal",
            "EARLY_WARNING": "badge-risk-warning",
            "HIGH_RISK": "badge-risk-high",
            "CRITICAL": "badge-risk-critical"
        }.get(risk_level, "badge-risk-normal")
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Operational Risk Status</div>
            <div style="margin-top: 10px;">
                <span class="{risk_badge_cls}">{risk_level.replace('_', ' ')}</span>
            </div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:8px;">
                {f'Anomaly Streak: {analysis.get("anomaly_streak", 0)} ticks' if analysis.get("persistent_anomaly") else 'Persistent debounce active'}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with stat_c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Failure Mode</div>
            <div class="metric-value" style="font-size: 1.35rem; color: {'#38bdf8' if pred_failure == 'NONE' else '#f87171'};">
                {pred_failure.replace('_', ' ')}
            </div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">
                Failure Probability: <b>{fail_prob * 100:.1f}%</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with stat_c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Engine Telemetry & ID</div>
            <div class="metric-value" style="font-size: 1.25rem; color: #cbd5e1;">
                {sim.engine_id}
            </div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">
                Op Hours: <b>{sensors.get('operating_hours', 250.0):.1f} hrs</b> | Step: <b>#{sim.step_count}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------------
    # SECTION 2: SIMULATION CONTROLS & PROGRESSIVE FAULT INJECTION
    # -------------------------------------------------------------
    st.markdown("### 2. SIMULATION CONTROLS & PROGRESSIVE FAULT INJECTION")
    
    sim_box = st.container()
    with sim_box:
        sim_c1, sim_c2, sim_c3, sim_c4, sim_c5 = st.columns([2, 2, 2, 2, 2])
        
        with sim_c1:
            if st.button("▶️ Step Simulation (+1 Tick)", use_container_width=True, type="primary"):
                execute_sim_step()
                st.rerun()
        
        with sim_c2:
            if st.button("🔄 Step 5 Ticks", use_container_width=True):
                for _ in range(5):
                    execute_sim_step()
                st.rerun()

        with sim_c3:
            auto_sim = st.toggle("⚡ Continuous Run", value=st.session_state["ew_sim_running"], key="tg_cont_run")
            st.session_state["ew_sim_running"] = auto_sim
            if auto_sim:
                time.sleep(0.4)
                execute_sim_step()
                st.rerun()

        with sim_c4:
            if st.button("🧹 Reset Baseline", use_container_width=True):
                sim.clear_failure()
                sim.step_count = 0
                st.session_state["ew_alert_manager"].clear()
                st.session_state["ew_history"].clear()
                st.session_state["ew_engine"].set_engine_profile(st.session_state["ew_profile_name"])
                execute_sim_step()
                st.success("Engine restored to healthy nominal state.")
                st.rerun()

        with sim_c5:
            active_fault_label = sim.active_failure if sim.active_failure != "NONE" else "NOMINAL (Healthy)"
            fault_color = "#34d399" if sim.active_failure == "NONE" else "#f87171"
            st.markdown(f"""
            <div style="font-size:0.75rem; color:#94a3b8; font-weight:600;">ACTIVE INJECTED FAULT:</div>
            <div style="color:{fault_color}; font-weight:700; font-size:0.95rem;">{active_fault_label}</div>
            <div style="font-size:0.72rem; color:#64748b;">Intensity: {sim.failure_intensity*100:.0f}%</div>
            """, unsafe_allow_html=True)

        # Fault Injection Controls Bar
        st.markdown("**Inject Progressive Degradation (Observe slope & early warning triggers):**")
        inj_c1, inj_c2, inj_c3, inj_c4, inj_c5, inj_c6 = st.columns(6)
        
        with inj_c1:
            if st.button("🔥 Overheating", use_container_width=True):
                sim.inject_failure("OVERHEATING")
                st.warning("Progressive Overheating injected! (Thermal climb will escalate)")
                st.rerun()

        with inj_c2:
            if st.button("🛢️ Low Oil Pressure", use_container_width=True):
                sim.inject_failure("LOW_OIL_PRESSURE")
                st.warning("Progressive Oil Pressure Decay injected!")
                st.rerun()

        with inj_c3:
            if st.button("⛽ Fuel Starvation", use_container_width=True):
                sim.inject_failure("FUEL_SYSTEM")
                st.warning("Progressive Fuel Starvation / Lean Burn injected!")
                st.rerun()

        with inj_c4:
            if st.button("⚙️ Bearing Vibration", use_container_width=True):
                sim.inject_failure("BEARING_VIBRATION")
                st.warning("Progressive Bearing Spalling & Vibration Growth injected!")
                st.rerun()

        with inj_c5:
            if st.button("💥 Cylinder Misfire", use_container_width=True):
                sim.inject_failure("MISFIRE")
                st.warning("Combustion Misfire injected!")
                st.rerun()

        with inj_c6:
            if st.button("✅ Clear Fault", use_container_width=True):
                sim.clear_failure()
                st.success("Fault cleared. Normalizing...")
                st.rerun()

    st.markdown("---")

    # -------------------------------------------------------------
    # SECTION 3: 12 PRIMARY SENSOR PARAMETERS COCKPIT
    # -------------------------------------------------------------
    st.markdown("### 3. LIVE 12-PARAMETER SENSOR PANEL")
    
    # 12 Sensor Definitions
    sensor_meta = [
        ("RPM", "Engine RPM", "RPM", f"{sensors.get('RPM', 0):.0f}", "Baseline: 4200 - 5200"),
        ("engine_temperature", "Engine Temp (CHT)", "°C", f"{sensors.get('engine_temperature', 0):.1f}", "Limits: 75 - 115°C"),
        ("oil_pressure", "Oil Pressure", "bar", f"{sensors.get('oil_pressure', 0):.2f}", "Limits: 2.5 - 5.0 bar"),
        ("oil_temperature", "Oil Temperature", "°C", f"{sensors.get('oil_temperature', 0):.1f}", "Limits: 80 - 110°C"),
        ("fuel_pressure", "Fuel Pressure", "bar", f"{sensors.get('fuel_pressure', 0):.2f}", "Limits: 2.8 - 3.4 bar"),
        ("fuel_flow", "Fuel Flow Rate", "L/h", f"{sensors.get('fuel_flow', 0):.1f}", "Limits: 8.0 - 28.0 L/h"),
        ("EGT", "Exhaust Gas (EGT)", "°C", f"{sensors.get('EGT', 0):.0f}", "Limits: 650 - 820°C"),
        ("vibration", "Engine Vibration", "g", f"{sensors.get('vibration', 0):.2f}", "Limit: < 2.0 g RMS"),
        ("throttle", "Throttle Command", "%", f"{sensors.get('throttle', 0):.1f}", "Target Flight: 65%"),
        ("intake_pressure", "Manifold Pressure", "kPa", f"{sensors.get('intake_pressure', 0):.1f}", "Nominal: 90 - 115 kPa"),
        ("ambient_temperature", "Ambient Temp", "°C", f"{sensors.get('ambient_temperature', 0):.1f}", "ISA Flight Temp"),
        ("ambient_pressure", "Ambient Pressure", "kPa", f"{sensors.get('ambient_pressure', 0):.1f}", "Atmospheric: ~95 kPa"),
    ]

    # Grid of 4 columns x 3 rows
    for r in range(3):
        cols = st.columns(4)
        for c in range(4):
            idx = r * 4 + c
            if idx < len(sensor_meta):
                code, label, unit, val, sub = sensor_meta[idx]
                with cols[c]:
                    st.markdown(f"""
                    <div class="sensor-box">
                        <div class="sensor-name">{label}</div>
                        <div class="sensor-val">{val}<span class="sensor-unit">{unit}</span></div>
                        <div class="sensor-sub">{sub}</div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("---")

    # -------------------------------------------------------------
    # SECTION 4: INTERACTIVE TIME-SERIES GRAPHS & COMPARISONS
    # -------------------------------------------------------------
    st.markdown("### 4. INTERACTIVE TIME-SERIES & TREND DRILLDOWN")
    
    # Prepare DataFrame from rolling history
    hist_records = []
    for h in st.session_state["ew_history"]:
        row = {"timestamp": h["timestamp"], "step": h["step"]}
        row.update(h["sensor_data"])
        row["health_score"] = h["analysis"]["health_score"]
        row["failure_prob"] = h["analysis"]["failure_probability"] * 100.0
        hist_records.append(row)
    
    df_hist = pd.DataFrame(hist_records)

    chart_c1, chart_c2 = st.columns([1, 3])
    
    with chart_c1:
        st.markdown("**Chart Controls:**")
        selected_sensor_1 = st.selectbox(
            "Primary Parameter:",
            ["engine_temperature", "oil_pressure", "vibration", "EGT", "RPM", "fuel_pressure", "fuel_flow", "health_score"],
            index=0
        )
        selected_sensor_2 = st.selectbox(
            "Comparison Parameter (Overlay):",
            ["oil_temperature", "vibration", "oil_pressure", "failure_prob", "throttle", "intake_pressure", "None"],
            index=0
        )
        time_window = st.slider("Historical Buffer Window (Ticks):", min_value=15, max_value=min(300, max(20, len(df_hist))), value=min(60, len(df_hist)))

    with chart_c2:
        df_plot = df_hist.tail(time_window)
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Primary parameter trace
        fig.add_trace(
            go.Scatter(
                x=df_plot["step"],
                y=df_plot[selected_sensor_1],
                name=selected_sensor_1.replace("_", " ").title(),
                line=dict(color="#38bdf8", width=2.5),
                mode="lines+markers"
            ),
            secondary_y=False
        )
        
        # Secondary comparison trace
        if selected_sensor_2 != "None" and selected_sensor_2 in df_plot.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["step"],
                    y=df_plot[selected_sensor_2],
                    name=selected_sensor_2.replace("_", " ").title(),
                    line=dict(color="#f59e0b", width=2, dash="dash"),
                    mode="lines"
                ),
                secondary_y=True
            )

        fig.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.4)",
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            font=dict(family="Satoshi, sans-serif", color="#94a3b8"),
            margin=dict(l=40, r=40, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            height=320,
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.1)", title_text="Simulation Tick")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.1)", title_text=selected_sensor_1.replace("_", " ").title(), secondary_y=False)
        if selected_sensor_2 != "None":
            fig.update_yaxes(showgrid=False, title_text=selected_sensor_2.replace("_", " ").title(), secondary_y=True)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # -------------------------------------------------------------
    # SECTION 5: EXPLAINABLE AI (XAI) & ACTIONABLE ALERTS
    # -------------------------------------------------------------
    st.markdown("### 5. EXPLAINABLE AI & ACTIONABLE EARLY WARNING ALERTS")
    
    xai_col, alert_col = st.columns([1, 1])

    with xai_col:
        st.markdown("#### 🧠 Transparent Reasoning & Sensor Attribution")
        xai = analysis.get("xai", {})
        diag_reason = xai.get("diagnostic_summary") or xai.get("diagnostic_reasoning", "All monitored sensor trends operating within healthy nominal boundaries.")
        top_params = xai.get("top_contributing_parameters", [])

        st.info(f"**Diagnostic Reasoning:**\n\n{diag_reason}")
        
        st.markdown("**Top Deviating Parameters (Relative to Nominal Baseline):**")
        if top_params:
            for p in top_params[:4]:
                param_name = p["label"]
                pct = p.get("pct_deviation", p.get("percent_deviation", 0.0))
                sign = "+" if pct >= 0 else ""
                curr = p["current_value"]
                
                bar_color = "#f87171" if abs(pct) > 25 else "#fbbf24" if abs(pct) > 10 else "#38bdf8"
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; margin-bottom:4px; font-size:0.85rem;">
                    <span><b>{param_name}</b> ({curr})</span>
                    <span style="color:{bar_color}; font-weight:700;">{sign}{pct:.1f}% deviation</span>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(1.0, abs(pct) / 60.0))
        else:
            st.caption("No abnormal deviations detected.")

    with alert_col:
        st.markdown("#### 🚨 Actionable Maintenance & Early Warning Alerts")
        alerts = st.session_state["ew_alert_manager"].get_recent_alerts(limit=5)
        
        if not alerts:
            st.success("✅ **No active alerts.** All 12 parameters nominal and trend slopes stable.")
        else:
            for a in alerts:
                severity_class = "alert-card-crit" if a["severity"] == "CRITICAL" else "alert-card-warn"
                icon = "🔴" if a["severity"] == "CRITICAL" else "⚠️"
                st.markdown(f"""
                <div class="{severity_class}">
                    <div style="font-weight:700; font-size:0.85rem; color:#f8fafc;">
                        {icon} [{a['severity']}] {a['parameter']} (Val: {a['current_value']} | Base: {a['baseline_value']})
                    </div>
                    <div style="font-size:0.78rem; color:#cbd5e1; margin-top:3px;">
                        <b>Cause:</b> {a['probable_cause']}
                    </div>
                    <div style="font-size:0.75rem; color:#38bdf8; margin-top:3px;">
                        <b>Recommended Action:</b> {a['recommended_action']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            if st.button("Clear Alert History", key="btn_clear_alerts"):
                st.session_state["ew_alert_manager"].clear()
                st.rerun()

    st.markdown("---")

    # -------------------------------------------------------------
    # SECTION 6: HISTORICAL FAILURE ANALYSIS & TIMELINE PROGRESSION
    # -------------------------------------------------------------
    st.markdown("### 6. POST-INCIDENT ROOT CAUSE TIMELINE & PROGRESSION")
    
    analyzer: HistoricalFailureAnalyzer = services["historical"]
    incidents = analyzer.get_all_incidents()
    inc_ids = [inc["incident_id"] for inc in incidents]
    
    hist_sel_c1, hist_sel_c2 = st.columns([1, 2])
    
    with hist_sel_c1:
        selected_inc_id = st.selectbox("Select Past Engine Incident:", inc_ids, key="sb_historical_inc")
        chosen_inc = analyzer.get_incident_by_id(selected_inc_id)

    with hist_sel_c2:
        lead_min = chosen_inc["lead_time_seconds"] / 60.0
        st.markdown(f"""
        <div class="metric-card" style="padding:10px 16px;">
            <b style="color:#f87171;">Incident Summary:</b> {chosen_inc['summary']}<br>
            <b>First Sensor Altered:</b> <code style="color:#38bdf8;">{chosen_inc['first_sensor_changed']}</code> &nbsp;|&nbsp;
            <b>Early Warning Lead Time:</b> <span style="color:#34d399; font-weight:700;">{lead_min:.1f} minutes</span> before limit breach
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Incident Progression Timeline:")
    t_cols = st.columns(len(chosen_inc["timeline"]))
    
    for i, step in enumerate(chosen_inc["timeline"]):
        with t_cols[i]:
            phase = step["phase"]
            color = "#10b981" if phase == "NORMAL" else "#fbbf24" if phase in ("MINOR DEVIATION", "ANOMALY") else "#f97316" if phase == "DEGRADATION" else "#ef4444"
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.6); border-top: 3px solid {color}; border-radius:4px; padding:8px 6px; min-height:120px;">
                <div style="font-weight:700; font-size:0.75rem; color:{color};">{phase}</div>
                <div style="font-size:0.7rem; color:#64748b;">{step['timestamp']}</div>
                <div style="font-size:0.72rem; color:#cbd5e1; margin-top:4px;">{step['description']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:rgba(30,41,59,0.5); border:1px solid rgba(148,163,184,0.2); border-radius:8px; padding:12px; margin-top:14px; font-size:0.85rem;">
        💡 <b>Forensic Finding:</b> {chosen_inc['root_cause_finding']}<br>
        🛡️ <b>Preventative Recommendation:</b> {chosen_inc['preventative_action']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # -------------------------------------------------------------
    # SECTION 7: MODEL EVALUATION & SAFETY METRICS
    # -------------------------------------------------------------
    with st.expander("📊 AI / ML Model Evaluation & Safety Metrics Report (Recall & Low False Negatives)"):
        eval_file = PROJECT_ROOT / "models" / "evaluation_report.json"
        if eval_file.exists():
            import json
            with open(eval_file, "r") as f:
                report = json.load(f)
            
            ev_c1, ev_c2, ev_c3, ev_c4 = st.columns(4)
            ev_c1.metric("Recall (Safety)", f"{report.get('recall_weighted', 0)*100:.2f}%", help="Maximizing recall prevents undetected engine failures.")
            ev_c2.metric("False Negative Rate", f"{report.get('false_negative_rate_safety', 0)*100:.2f}%", help="Percentage of true failures missed by model.")
            ev_c3.metric("ROC-AUC Score", f"{report.get('roc_auc_macro', 0):.4f}", help="Separation quality between healthy and degraded states.")
            ev_c4.metric("Test Accuracy", f"{report.get('accuracy', 0)*100:.2f}%")

            st.markdown("##### Detailed Classification Report:")
            if "classification_report" in report:
                cr_df = pd.DataFrame(report["classification_report"]).transpose()
                st.dataframe(cr_df, use_container_width=True)
        else:
            st.info("Run `python ml/evaluate.py` to generate model evaluation metrics.")


if __name__ == "__main__":
    st.set_page_config(
        page_title="AI Early Engine Failure Detection & Prediction",
        page_icon="⚡",
        layout="wide"
    )
    render_early_warning_dashboard()
