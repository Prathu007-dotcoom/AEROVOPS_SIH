import sys
import time
import threading
from pathlib import Path
from datetime import datetime

# Add project root to Python path so Database / Backend packages resolve
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import os
import glob
import json
import streamlit.components.v1 as components
from cryptography.fernet import Fernet
from sklearn.ensemble import IsolationForest
from Frontend.early_warning_dashboard import render_early_warning_dashboard
from Backend.database_service import (
    save_telemetry_file,
    save_flight_result,
    get_telemetry_file_id,
    get_all_flight_history,
    create_live_session,
    update_live_session_identity,
    save_live_telemetry_batch,
    save_live_anomaly,
    close_live_session,
    get_all_live_sessions,
    get_live_session_anomalies,
)
from Backend.subsystem_diagnostics import (
    AUXILIARY_SENSORS,
    CORE_SENSORS,
    detect_available_sensors,
    standardize_dataframe_columns,
    synthesize_virtual_sensors,
    evaluate_auxiliary_health
)

# ==========================================
# 1. PAGE SETUP & SHARP HIGH-TECH STYLING
# ==========================================
st.set_page_config(
    page_title="MALE UAV Digital Twin | Telemetry & Encryption Suite",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Tech Cyber CSS (100% Crisp & Sharp, Zero Blur Dark Theme)
st.markdown("""
<style>
    /* 1. Import Satoshi directly from Fontshare with weights 400, 500, 600, 700, 900 (Black) */
    @import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,600,700,900&display=swap');

    /* Main App Dark Theme Background & Fonts */
    .stApp {
        background-color: #070a13 !important;
        color: #f1f5f9 !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 500;
    }

    .block-container {
        max-width: 1400px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* App Header Styling */
    .app-header {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }

    .app-title {
        font-family: 'Satoshi', sans-serif;
        font-weight: 900;
        font-size: 2rem;
        color: #38bdf8;
        letter-spacing: 1px;
        margin: 0;
        text-shadow: 0 0 15px rgba(56, 189, 248, 0.25);
    }

    .app-subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 5px;
    }

    /* Glass Card Component */
    .glass-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }

    /* Status Badges */
    .badge-secure {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
        font-family: 'Satoshi', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.5px;
    }

    .badge-warning-box {
        padding: 14px 18px;
        border-radius: 10px;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid #f59e0b;
        color: #fef08a;
        font-family: 'Satoshi', sans-serif;
        font-size: 1rem;
        margin-bottom: 18px;
    }

    /* CRITICAL: Preserve Streamlit Material Symbols & Icons from font-family override */
    [data-testid="stIconMaterial"],
    .material-symbols-rounded,
    .material-symbols-outlined,
    [class*="material-symbols"],
    [data-testid="stSidebar"] [data-testid="stIconMaterial"],
    [data-testid="stSidebar"] .material-symbols-rounded,
    [data-testid="stSidebar"] .material-symbols-outlined,
    [data-testid="stSidebar"] [class*="material-symbols"],
    [data-testid="stFileUploader"] [data-testid="stIconMaterial"],
    [data-testid="stFileUploader"] .material-symbols-rounded,
    [data-testid="stFileUploader"] [class*="material-symbols"],
    [data-testid="stExpander"] [data-testid="stIconMaterial"],
    [data-testid="stExpander"] .material-symbols-rounded,
    [data-testid="stExpander"] [class*="material-symbols"] {
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
        font-weight: normal !important;
        font-style: normal !important;
        line-height: 1 !important;
        display: inline-block !important;
        vertical-align: middle !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        word-wrap: normal !important;
        direction: ltr !important;
    }

    /* Sidebar Dark Styling */
    [data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid #1e293b !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
        font-family: 'Satoshi', sans-serif;
    }

    /* Streamlit Expander Dark Styling & Alignment */
    [data-testid="stExpander"] {
        background-color: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 10px !important;
        margin-top: 8px !important;
        margin-bottom: 8px !important;
    }

    [data-testid="stExpander"] summary {
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        padding: 10px 14px !important;
        color: #e2e8f0 !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }

    [data-testid="stExpander"] summary:hover {
        color: #38bdf8 !important;
    }

    /* Metrics Cards Dark Styling */
    [data-testid="stMetric"] {
        background: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 10px !important;
        padding: 14px 16px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
    }

    [data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 500;
        font-size: 0.85rem !important;
        letter-spacing: 0.5px !important;
    }

    [data-testid="stMetricValue"] div {
        color: #38bdf8 !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 800 !important;
    }

    /* Streamlit Buttons Dark Mode */
    .stButton > button {
        border-radius: 8px !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
        transition: all 0.2s ease-in-out !important;
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
    }

    .stButton > button:hover {
        background-color: #334155 !important;
        border-color: #38bdf8 !important;
        color: #38bdf8 !important;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.2) !important;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3) !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.4) !important;
    }

    /* Input Fields & Select Boxes Dark Styling */
    .stTextInput input, .stSelectbox select, [data-baseweb="select"] {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-family: 'Satoshi', sans-serif !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
        border-color: #334155 !important;
    }

    div[role="listbox"] ul {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
    }

    li[role="option"] {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
    }

    li[role="option"]:hover {
        background-color: #1e293b !important;
        color: #38bdf8 !important;
    }

    /* File Uploaders Dark Styling & Alignment */
    [data-testid="stFileUploader"] {
        background-color: #0f172a !important;
        border: 1px dashed #334155 !important;
        border-radius: 10px !important;
        padding: 12px !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: #0f172a !important;
        padding: 8px !important;
    }

    [data-testid="stFileUploader"] button {
        border-radius: 8px !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 600 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 6px !important;
    }

    [data-testid="stFileUploader"] small {
        color: #94a3b8 !important;
        font-family: 'Satoshi', sans-serif !important;
        font-size: 0.8rem !important;
    }

    /* DataFrame Table Dark Mode Styling */
    .stDataFrame {
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
        background-color: #0f172a !important;
    }

    div[data-testid="stDataFrame"] iframe {
        color-scheme: dark !important;
    }

    /* Code Blocks */
    pre, code {
        background-color: #0f172a !important;
        color: #38bdf8 !important;
        border: 1px solid #1e293b !important;
        border-radius: 6px !important;
    }

    /* Headings & Text */
    h1 {
        color: #f8fafc !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 900 !important;
        letter-spacing: 0.5px !important;
    }

    h2, h3 {
        color: #f8fafc !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
    }

    h4, h5, h6 {
        color: #f8fafc !important;
        font-family: 'Satoshi', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
    }

    p, label, .stMarkdown {
        color: #cbd5e1;
        font-family: 'Satoshi', sans-serif;
        font-weight: 400;
    }

    span:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]) {
        font-family: 'Satoshi', sans-serif;
    }

    .stCaption {
        color: #64748b !important;
    }

    /* Custom Scrollbars */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #070a13;
    }
    ::-webkit-scrollbar-thumb {
        background: #1e293b;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #334155;
    }
</style>
""",
    unsafe_allow_html=True,
)
# Session State for Tab Navigation
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "monitor"

# Session State for Telemetry Source
if "telemetry_source" not in st.session_state:
    st.session_state["telemetry_source"] = "excel"   # "excel" | "live"

# Session State for Live MAVLink
if "live_receiver" not in st.session_state:
    st.session_state["live_receiver"] = None          # MAVLinkTelemetrySource instance
if "live_session_id" not in st.session_state:
    st.session_state["live_session_id"] = None
if "live_session_db_id" not in st.session_state:
    st.session_state["live_session_db_id"] = None
if "live_records_buffer" not in st.session_state:
    st.session_state["live_records_buffer"] = []
if "live_anomaly_count" not in st.session_state:
    st.session_state["live_anomaly_count"] = 0
if "live_record_count" not in st.session_state:
    st.session_state["live_record_count"] = 0
if "live_history" not in st.session_state:
    st.session_state["live_history"] = []   # rolling list of dicts for chart

# Helper: Auto-scan system for access key
def scan_system_for_key():
    """Scans system directory and session state for valid Fernet access key."""
    if "session_access_key" in st.session_state and st.session_state["session_access_key"]:
        try:
            fernet = Fernet(st.session_state["session_access_key"])
            return fernet, "Session Generated Key", "Active Session Key"
        except Exception:
            pass

    for kpath in ["uav_secret.key", "../uav_secret.key"]:
        if os.path.exists(kpath):
            try:
                with open(kpath, "rb") as kf:
                    key_bytes = kf.read().strip()
                    fernet = Fernet(key_bytes)
                    return fernet, f"System File ('{os.path.basename(kpath)}')", os.path.basename(kpath)
            except Exception:
                pass

    key_files = glob.glob("*.key") + glob.glob("../*.key")
    for kpath in key_files:
        try:
            with open(kpath, "rb") as kf:
                key_bytes = kf.read().strip()
                fernet = Fernet(key_bytes)
                return fernet, f"Auto-Discovered ('{os.path.basename(kpath)}')", os.path.basename(kpath)
        except Exception:
            continue

    return None, None, None

system_fernet, key_src_label, key_filename = scan_system_for_key()

# App Header Banner
st.markdown(f"""
<div class="app-header">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
        <div>
            <h1 class="app-title">✈️ MALE UAV TELEMETRY SYSTEM</h1>
            <p class="app-subtitle">Secure UAV Telemetry & Flight Monitoring</p>
        </div>
        <div>
            {f'<span class="badge-secure" style="white-space:nowrap;">🔒 KEY: {key_filename}</span>' if system_fernet else '<span style="white-space:nowrap; padding:7px 18px; border-radius:20px; background:rgba(245,158,11,0.18); border:1px solid #f59e0b; color:#fbbf24; font-family:\'Satoshi\', sans-serif; font-weight:700; font-size:0.85rem; letter-spacing:0.5px; display:inline-block;">⚠️ NO KEY LOADED</span>'}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 2. AI MODEL INITIALIZATION
# ==========================================
@st.cache_resource
def load_ai():
    """Loads existing model or trains IsolationForest model."""
    for model_path in ["uav_engine_ai.pkl", "../uav_engine_ai.pkl"]:
        if os.path.exists(model_path):
            try:
                return joblib.load(model_path)
            except Exception:
                pass
    
    np.random.seed(42)
    nominal_rpm = np.random.normal(5200, 150, 500)
    nominal_cht = np.random.normal(165, 5, 500)
    nominal_oil = np.random.normal(4.8, 0.3, 500)
    
    df_train = pd.DataFrame({'RPM': nominal_rpm, 'CHT': nominal_cht, 'Oil_Pressure': nominal_oil})
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(df_train)
    joblib.dump(model, "uav_engine_ai.pkl")
    return model

ai_model = load_ai()

def run_ai_scan_batch(model, df):
    """Computes AI anomaly scores for full DataFrame in advance for smooth playback."""
    try:
        eval_df = df.copy()
        if "RPM" not in eval_df.columns:
            eval_df["RPM"] = 5200.0
        if "CHT" not in eval_df.columns:
            eval_df["CHT"] = 165.0
        if "Oil_Pressure" not in eval_df.columns:
            eval_df["Oil_Pressure"] = 4.8
            
        predictions = model.predict(eval_df[['RPM', 'CHT', 'Oil_Pressure']])
        results = []
        for p in predictions:
            if p == -1:
                results.append({"text": "🚨 AI ALERT: Statistically unusual telemetry pattern detected.", "theme": "red", "status": "ANOMALY"})
            else:
                results.append({"text": "✅ AI STATUS: Telemetry pattern is within the learned baseline.", "theme": "green", "status": "NOMINAL"})
        return results
    except Exception as e:
        return [{"text": "✅ AI STATUS: Telemetry stream active.", "theme": "green", "status": "NOMINAL"} for _ in range(len(df))]


def run_ai_single(model, rpm, cht, oil):
    """Run AI anomaly detection on a single telemetry point. Returns True if anomaly."""
    try:
        row = pd.DataFrame([[rpm, cht, oil]], columns=['RPM', 'CHT', 'Oil_Pressure'])
        pred = model.predict(row)[0]
        return pred == -1
    except Exception:
        return False


def engineering_check_single(rpm, cht, oil):
    """
    Run engineering safety checks on a single telemetry point.
    Returns (severity, list_of_violations).
    """
    violations = []
    severity = "NOMINAL"

    if rpm is not None:
        if rpm < 1000 or rpm > 6500:
            violations.append({"parameter": "RPM", "value": rpm,
                                "min": 1000, "max": 6500, "severity": "CRITICAL",
                                "type": "ENGINEERING",
                                "desc": f"RPM {rpm:.0f} outside safe range [1000–6500]"})
            severity = "CRITICAL"
        elif rpm > 6000:
            violations.append({"parameter": "RPM", "value": rpm,
                                "min": None, "max": 6000, "severity": "WARNING",
                                "type": "ENGINEERING",
                                "desc": f"RPM {rpm:.0f} above warning threshold (6000)"})
            if severity != "CRITICAL":
                severity = "WARNING"

    if cht is not None:
        if cht > 200:
            violations.append({"parameter": "CHT", "value": cht,
                                "min": None, "max": 200, "severity": "CRITICAL",
                                "type": "ENGINEERING",
                                "desc": f"CHT {cht:.1f}°C exceeds critical limit (200°C)"})
            severity = "CRITICAL"
        elif cht > 190:
            violations.append({"parameter": "CHT", "value": cht,
                                "min": None, "max": 190, "severity": "WARNING",
                                "type": "ENGINEERING",
                                "desc": f"CHT {cht:.1f}°C exceeds warning threshold (190°C)"})
            if severity != "CRITICAL":
                severity = "WARNING"

    if oil is not None:
        if oil < 2.5 or oil > 6.5:
            violations.append({"parameter": "Oil_Pressure", "value": oil,
                                "min": 2.5, "max": 6.5, "severity": "CRITICAL",
                                "type": "ENGINEERING",
                                "desc": f"Oil pressure {oil:.2f} bar outside safe range [2.5–6.5]"})
            severity = "CRITICAL"
        elif oil < 3.0 or oil > 5.5:
            violations.append({"parameter": "Oil_Pressure", "value": oil,
                                "min": 3.0, "max": 5.5, "severity": "WARNING",
                                "type": "ENGINEERING",
                                "desc": f"Oil pressure {oil:.2f} bar in warning zone [3.0–5.5]"})
            if severity != "CRITICAL":
                severity = "WARNING"

    return severity, violations


def build_live_conn_string(conn_type, address, baud=57600):
    """Build pymavlink connection string from UI inputs."""
    if conn_type == "UDP":
        # address format: host:port
        if ":" in address:
            host, port = address.rsplit(":", 1)
        else:
            host, port = "0.0.0.0", address
        return f"udpin:{host}:{port}"
    elif conn_type == "TCP":
        if ":" in address:
            host, port = address.rsplit(":", 1)
        else:
            host, port = address, "5760"
        return f"tcp:{host}:{port}"
    elif conn_type == "Serial/USB":
        return address   # e.g. "COM3" or "/dev/ttyUSB0"
    return address

# ==========================================
# 3. INTERACTIVE TAB NAVIGATION BUTTONS
# ==========================================
col_nav1, col_nav2, col_nav3, col_nav4 = st.columns(4)
with col_nav1:
    if st.button("Telemetry Encryptor", use_container_width=True, type="primary" if st.session_state["active_tab"] == "convert" else "secondary", key="nav_btn_convert"):
        st.session_state["active_tab"] = "convert"
        st.rerun()

with col_nav2:
    if st.button("Live Telemetry Monitor", use_container_width=True, type="primary" if st.session_state["active_tab"] == "monitor" else "secondary", key="nav_btn_monitor"):
        st.session_state["active_tab"] = "monitor"
        st.rerun()

with col_nav3:
    if st.button("Flight History", use_container_width=True, type="primary" if st.session_state["active_tab"] == "history" else "secondary", key="nav_btn_history"):
        st.session_state["active_tab"] = "history"
        st.rerun()

with col_nav4:
    if st.button("⚡ AI Early Engine Failure", use_container_width=True, type="primary" if st.session_state["active_tab"] == "early_warning" else "secondary", key="nav_btn_early_warning"):
        st.session_state["active_tab"] = "early_warning"
        st.rerun()

st.markdown("---")

# ==========================================
# 4. TAB 1: EXCEL ENCRYPTOR
# ==========================================
if st.session_state["active_tab"] == "convert":
    st.markdown("""
    <div class="glass-card">
        <h3 style="color:#38bdf8; font-family: 'Satoshi', sans-serif; margin-top:0;">Telemetry Encryption & Key Generator</h3>
        <p style="color:#94a3b8;">Convert raw flight telemetry (Excel <code>.xlsx</code> / <code>.xls</code> or <code>.csv</code>) into encrypted binary payload (<code>.enc</code>) protected by AES 256-bit cryptography.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_up, col_key_opt = st.columns([2, 1])
    
    with col_up:
        raw_file = st.file_uploader("Upload Raw Flight Data (Excel or CSV)", type=["xlsx", "xls", "csv"], key="raw_telemetry_uploader")
    
    with col_key_opt:
        st.write("🔑 **Key Strategy**")
        key_option = st.radio("Access Key Mode:", ["Generate New Access Key", "Use Custom Key String"], key="key_mode")
        custom_key_input = ""
        if key_option == "Use Custom Key String":
            custom_key_input = st.text_input("Paste 32-byte Fernet Key:", type="password")

    if raw_file is not None:
        try:
            filename = raw_file.name
            df_raw = pd.read_csv(raw_file) if filename.endswith(".csv") else pd.read_excel(raw_file)

            sensor_detect = detect_available_sensors(df_raw)
            core_found = sensor_detect["core_present"]
            aux_found = sensor_detect["aux_present"]

            st.success(f"✅ Data Loaded: **{len(df_raw)} records** found with columns: `{', '.join(df_raw.columns)}`")
            col_det1, col_det2 = st.columns(2)
            with col_det1:
                st.markdown(f"**Core Sensors Detected:** `{'`, `'.join(core_found) if core_found else 'None'}`")
            with col_det2:
                st.markdown(f"**Auxiliary Sensors Detected:** `{'`, `'.join(aux_found) if aux_found else 'None (3-Core Telemetry)'}`")
            st.dataframe(df_raw.head(5), use_container_width=True)

            if st.button("🔒 Convert & Encrypt Data Payload", type="primary", use_container_width=True, key="btn_convert_encrypt"):
                secret_key = Fernet.generate_key() if key_option == "Generate New Access Key" else custom_key_input.encode('utf-8')

                csv_buffer = io.StringIO()
                df_raw.to_csv(csv_buffer, index=False)
                raw_bytes = csv_buffer.getvalue().encode('utf-8')

                fernet = Fernet(secret_key)
                encrypted_bytes = fernet.encrypt(raw_bytes)

                # Save locally on system
                with open("uav_secret.key", "wb") as kf:
                    kf.write(secret_key)

                with open("secure_telemetry.enc", "wb") as ef:
                    ef.write(encrypted_bytes)

                # Save telemetry file record to Neon DB
                encrypted_filename = os.path.splitext(filename)[0] + ".enc"
                try:
                    db_file_id = save_telemetry_file(
                        original_filename=filename,
                        encrypted_filename=encrypted_filename,
                        file_size=len(encrypted_bytes),
                        encryption_method="Fernet",
                        status="Encrypted",
                    )
                    st.session_state["last_database_file_id"] = db_file_id
                    st.success(f"✅ Telemetry record saved to database (ID: {db_file_id})")
                except Exception as db_err:
                    st.warning(f"⚠️ Encryption done, but DB record could not be saved: {db_err}")

                # Update session state with fresh converted file & key
                st.session_state["session_access_key"] = secret_key
                st.session_state["active_enc_bytes"] = encrypted_bytes
                st.session_state["active_enc_name"] = f"Fresh Converted Payload ({filename})"
                st.session_state["last_converted_filename"] = filename
                st.session_state["encryption_complete"] = True
                st.session_state["auto_start"] = False
                st.success("🎉 Encryption Complete! Download options and access key are ready below.")

            if st.session_state.get("encryption_complete") and st.session_state.get("last_converted_filename") == filename:
                st.markdown("---")
                st.markdown("""
                <div class="glass-card" style="border: 1px solid #10b981; background: rgba(16, 185, 129, 0.08);">
                    <h3 style="color:#34d399; font-family: 'Satoshi', sans-serif; margin-top:0;">🎉 Encryption Complete & Ready for Download</h3>
                    <p style="color:#e2e8f0; margin-bottom: 12px;">Your flight telemetry data has been securely encrypted with AES-256 Fernet cryptography.</p>
                </div>
                """, unsafe_allow_html=True)

                enc_name = os.path.splitext(filename)[0] + ".enc"

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        label="📥 Download Encrypted Payload (.enc)",
                        data=st.session_state["active_enc_bytes"],
                        file_name=enc_name,
                        mime="application/octet-stream",
                        use_container_width=True,
                        type="primary"
                    )

                with dl_col2:
                    st.download_button(
                        label="🔑 Download Access Key (.key)",
                        data=st.session_state["session_access_key"],
                        file_name="uav_secret.key",
                        mime="text/plain",
                        use_container_width=True
                    )

                st.markdown("##### 🔐 Secret Access Key String:")
                key_str = st.session_state["session_access_key"].decode('utf-8') if isinstance(st.session_state["session_access_key"], bytes) else str(st.session_state["session_access_key"])
                st.code(key_str, language="text")
                st.caption("⚠️ Keep this access key safe. You will need it to decrypt and monitor this telemetry payload.")

                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("✈️ Switch to Live AI Monitor Tab", use_container_width=True, key="btn_switch_to_monitor"):
                    st.session_state["active_tab"] = "monitor"
                    st.session_state["telemetry_source"] = "excel"
                    st.session_state["auto_start"] = True
                    st.rerun()

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

# ==========================================
# 5. TAB 2: FLIGHT HISTORY
# ==========================================
elif st.session_state["active_tab"] == "history":
    st.markdown("""
    <div class="glass-card">
        <h2 style="color:#38bdf8; font-family: 'Satoshi', sans-serif; margin-top:0;">📋 Flight History</h2>
        <p style="color:#94a3b8;">
            All encrypted telemetry files and their completed flight-analysis results stored in Neon PostgreSQL.
        </p>
    </div>
    """, unsafe_allow_html=True)

    hist_tab1, hist_tab2 = st.tabs(["📊 Excel Flight History", "📡 Live UAV Sessions"])

    with hist_tab1:
        try:
            history_rows = get_all_flight_history()

            if not history_rows:
                st.info("📭 No flight records found. Encrypt and analyse a file first.")
            else:
                total_files  = len(set(f.id for f, _ in history_rows))
                result_rows  = [(f, r) for f, r in history_rows if r is not None]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("📁 Telemetry Files",   total_files)
                m2.metric("📊 Completed Flights", len(result_rows))
                if result_rows:
                    latest = result_rows[0][1]
                    m3.metric("🧠 Latest Anomalies", latest.anomaly_count)
                    m4.metric("❤️ Latest Health",    f"{latest.health_score:.1f}%")
                else:
                    m3.metric("🧠 Latest Anomalies", "—")
                    m4.metric("❤️ Latest Health",    "—")

                st.markdown("### 🗂️ Stored Flight Records")
                table_data = []
                for file_row, res in history_rows:
                    status_label = (
                        "🔴 Critical" if res and (
                            res.min_oil < 2.5 or res.max_oil > 6.5
                            or res.max_cht > 200 or res.max_rpm > 6500
                        )
                        else "🟠 Critical" if res and res.health_score < 50
                        else "🟡 Warning"  if res and res.health_score < 90
                        else "🟢 Healthy"  if res
                        else "⏳ Pending"
                    )
                    table_data.append({
                        "Flight ID":      res.id                      if res else "—",
                        "Telemetry ID":   file_row.id,
                        "Original File":  file_row.original_filename,
                        "Encrypted File": file_row.encrypted_filename,
                        "Records":        res.total_records           if res else "—",
                        "Max RPM":        round(res.max_rpm, 1)       if res else "—",
                        "Max CHT":        round(res.max_cht, 1)       if res else "—",
                        "Min Oil":        round(res.min_oil, 2)       if res else "—",
                        "Anomalies":      res.anomaly_count           if res else "—",
                        "Health":         f"{res.health_score:.1f}%" if res else "—",
                        "Status":         status_label,
                    })

                st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

                # ---- Detail View ----
                st.markdown("### 🔎 Flight Detail")
                selectable = [
                    (r.id, f"Flight #{r.id} — {f.original_filename} — {r.health_score:.1f}%")
                    for f, r in history_rows if r
                ]
                if selectable:
                    sel_id = st.selectbox(
                        "Select a completed flight",
                        options=[x[0] for x in selectable],
                        format_func=lambda x: next(lbl for fid, lbl in selectable if fid == x),
                    )
                    selected = next(
                        ((f, r) for f, r in history_rows if r and r.id == sel_id), None
                    )
                    if selected:
                        file_row, res = selected
                        st.markdown("---")
                        st.markdown(f"#### ✈️ Flight #{res.id}: `{file_row.original_filename}`")

                        d1, d2, d3, d4 = st.columns(4)
                        d1.metric("Telemetry Records", res.total_records)
                        d2.metric("Max RPM",           f"{res.max_rpm:.1f}")
                        d3.metric("Max CHT",           f"{res.max_cht:.1f} °C")
                        d4.metric("Min Oil",           f"{res.min_oil:.2f} Bar")

                        d5, d6, d7 = st.columns(3)
                        d5.metric("Max Oil",     f"{res.max_oil:.2f} Bar")
                        d6.metric("AI Anomalies", res.anomaly_count)
                        d7.metric("Health Score", f"{res.health_score:.1f}%")

                        eng_critical = (
                            res.min_oil < 2.5 or res.max_oil > 6.5
                            or res.max_cht > 200 or res.max_rpm > 6500
                        )
                        if eng_critical:
                            st.error("🔴 CRITICAL ENGINEERING CONDITION")
                        elif res.health_score >= 90:
                            st.success("🟢 Flight health status: HEALTHY")
                        elif res.health_score >= 75:
                            st.warning("🟡 Flight health status: WARNING")
                        elif res.health_score >= 50:
                            st.warning("🟠 Flight health status: CRITICAL")
                        else:
                            st.error("🔴 Flight health status: DANGER")

                        # Display Auxiliary Subsystems if recorded in database
                        if hasattr(res, "auxiliary_metrics") and res.auxiliary_metrics:
                            try:
                                aux_data = json.loads(res.auxiliary_metrics)
                                if aux_data:
                                    st.markdown("##### 🧩 Auxiliary Subsystems & Sensor Health")
                                    num_aux = len(aux_data)
                                    a_cols = st.columns(min(num_aux, 4))
                                    for a_i, (s_key, s_info) in enumerate(aux_data.items()):
                                        with a_cols[a_i % len(a_cols)]:
                                            st.metric(
                                                label=f"{s_info.get('name', s_key)}",
                                                value=f"{s_info.get('mean', 0.0):.1f} {s_info.get('unit', '')}",
                                                delta=f"{s_info.get('health_score', 100):.0f}% Health • {s_info.get('status', 'OK')}"
                                            )
                            except Exception:
                                pass

                        st.caption(
                            f"Encrypted file: {file_row.encrypted_filename} • "
                            f"Method: {file_row.encryption_method} • "
                            f"Status: {file_row.status}"
                        )
        except Exception as history_error:
            st.error(f"❌ Could not load flight history: {history_error}")

    with hist_tab2:
        try:
            live_rows = get_all_live_sessions()
            if not live_rows:
                st.info("📭 No live UAV sessions recorded yet. Connect to a MAVLink source in the Live Telemetry Monitor tab to record sessions.")
            else:
                total_live_sess = len(live_rows)
                total_live_records = sum(s.total_records or 0 for s in live_rows)
                total_live_anomalies = sum(s.anomaly_count or 0 for s in live_rows)

                lm1, lm2, lm3 = st.columns(3)
                lm1.metric("📡 Live Sessions", total_live_sess)
                lm2.metric("📦 Total Packets Logged", total_live_records)
                lm3.metric("🚨 Total Anomalies", total_live_anomalies)

                st.markdown("### 🗂️ Live UAV Telemetry Sessions")
                sess_table = []
                for s in live_rows:
                    sess_table.append({
                        "Session ID": s.session_id,
                        "Type": s.conn_type or "—",
                        "Address": s.conn_address or "—",
                        "Sys ID": s.sys_id if s.sys_id is not None else "—",
                        "Start Time": str(s.start_time).split(".")[0] if s.start_time else "—",
                        "End Time": str(s.end_time).split(".")[0] if s.end_time else "Active",
                        "Records": s.total_records or 0,
                        "Anomalies": s.anomaly_count or 0,
                        "Status": s.status or "ACTIVE",
                    })
                st.dataframe(pd.DataFrame(sess_table), use_container_width=True, hide_index=True)

                # Drill down into anomalies
                st.markdown("### 🔎 Live Session Anomalies Drilldown")
                sess_choices = [s.session_id for s in live_rows]
                sel_sess = st.selectbox("Select Live Session for Anomaly Details:", options=sess_choices, key="sel_live_sess")
                if sel_sess:
                    anoms = get_live_session_anomalies(sel_sess)
                    if not anoms:
                        st.success("✅ No anomalies recorded for this session.")
                    else:
                        anom_data = []
                        for a in anoms:
                            anom_data.append({
                                "Time": str(a.detected_at).split(".")[0] if a.detected_at else "—",
                                "Parameter": a.parameter or "—",
                                "Value": f"{a.value:.2f}" if a.value is not None else "—",
                                "Min": f"{a.threshold_min:.2f}" if a.threshold_min is not None else "—",
                                "Max": f"{a.threshold_max:.2f}" if a.threshold_max is not None else "—",
                                "Severity": a.severity or "—",
                                "Type": a.anomaly_type or "—",
                                "Description": a.description or "—",
                            })
                        st.dataframe(pd.DataFrame(anom_data), use_container_width=True, hide_index=True)
        except Exception as live_hist_err:
            st.error(f"❌ Could not load live sessions: {live_hist_err}")


# ==========================================
# 6. TAB 3: LIVE TELEMETRY & AI MONITOR
# ==========================================
elif st.session_state["active_tab"] == "monitor":

    # ── SOURCE SELECTOR ────────────────────────────────────────────────────
    st.markdown("""
    <div class="glass-card" style="padding:16px 20px; margin-bottom:16px;">
        <span style="font-family: 'Satoshi', sans-serif; color:#38bdf8; font-size:0.95rem; font-weight:700;
                     letter-spacing:1px;">📡 TELEMETRY DATA SOURCE</span>
    </div>
    """, unsafe_allow_html=True)

    src_col1, src_col2 = st.columns(2)
    with src_col1:
        if st.button(
            "📊 Excel Simulation",
            use_container_width=True,
            type="primary" if st.session_state["telemetry_source"] == "excel" else "secondary",
            key="btn_src_excel"
        ):
            # Disconnect any live receiver when switching away
            if st.session_state.get("live_receiver") is not None:
                try:
                    st.session_state["live_receiver"].disconnect()
                except Exception:
                    pass
                st.session_state["live_receiver"] = None
            st.session_state["telemetry_source"] = "excel"
            st.rerun()
    with src_col2:
        if st.button(
            "📡 Live UAV",
            use_container_width=True,
            type="primary" if st.session_state["telemetry_source"] == "live" else "secondary",
            key="btn_src_live"
        ):
            st.session_state["telemetry_source"] = "live"
            st.rerun()

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # BRANCH A — Excel Simulation (existing pipeline)
    # ══════════════════════════════════════════════════════════════════════
    if st.session_state["telemetry_source"] == "excel":
        st.sidebar.markdown("### 🎛️ Excel Simulation Controls")

        uploaded_enc = st.sidebar.file_uploader(
            "1. Upload Encrypted Data (.enc)",
            type=["enc"],
            key="enc_uploader",
            help="Upload your .enc encrypted flight data file."
        )

        with st.sidebar.expander("🔑 (Optional) Manual Key Override"):
            uploaded_key_file = st.file_uploader("Upload Custom Key (.key)", type=["key", "txt"], key="key_uploader")
            manual_key = st.text_input("Or Enter Key Text:", type="password", key="manual_key_input")

        playback_speed_val = st.sidebar.slider("Replay Speed (seconds per tick):", 0.1, 1.5, 0.4, step=0.1)

        # -------------------------------------------------------------
        # SENSOR SUITE CONFIGURATION (Core 3 + User-Selectable Auxiliary)
        # -------------------------------------------------------------
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🧩 Sensor Suite Configuration")
        st.sidebar.caption("Core-3 parameters are permanently active. Select optional auxiliary sensors on demand.")

        # Core Parameters (Locked)
        st.sidebar.markdown("""
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:8px 12px; margin-bottom:8px;">
            <div style="color:#64748b; font-size:0.75rem; text-transform:uppercase; font-weight:bold; margin-bottom:4px;">Core Telemetry (Mandatory):</div>
            <span style="color:#38bdf8; font-size:0.82rem; font-weight:600;">🔒 RPM</span> &nbsp;•&nbsp; 
            <span style="color:#38bdf8; font-size:0.82rem; font-weight:600;">🔒 CHT</span> &nbsp;•&nbsp; 
            <span style="color:#38bdf8; font-size:0.82rem; font-weight:600;">🔒 Oil Pressure</span>
        </div>
        """, unsafe_allow_html=True)

        # Initialize session state for auxiliary sensor toggles
        for aux_key in AUXILIARY_SENSORS:
            state_key = f"sensor_toggle_{aux_key}"
            if state_key not in st.session_state:
                st.session_state[state_key] = False

        active_aux_selected = []
        with st.sidebar.expander("⚙️ Auxiliary Sensors (User's Wish)", expanded=True):
            col_all, col_clr = st.columns(2)
            if col_all.button("Select All", key="btn_all_aux", use_container_width=True):
                for aux_k in AUXILIARY_SENSORS:
                    st.session_state[f"sensor_toggle_{aux_k}"] = True
                st.rerun()
            if col_clr.button("Clear All", key="btn_clr_aux", use_container_width=True):
                for aux_k in AUXILIARY_SENSORS:
                    st.session_state[f"sensor_toggle_{aux_k}"] = False
                st.rerun()

            for aux_k, aux_meta in AUXILIARY_SENSORS.items():
                state_k = f"sensor_toggle_{aux_k}"
                is_checked = st.checkbox(
                    f"{aux_meta['name']} ({aux_meta['unit']})",
                    value=st.session_state[state_k],
                    key=f"chk_{aux_k}",
                    help=aux_meta["desc"]
                )
                st.session_state[state_k] = is_checked
                if is_checked:
                    active_aux_selected.append(aux_k)

        enable_virtual_synthesis = st.sidebar.checkbox(
            "🧠 Digital Twin Sensor Estimator",
            value=True,
            help="If the loaded telemetry lacks the selected auxiliary sensors, use physics-informed virtual modeling to simulate synchronized data."
        )
        st.sidebar.markdown("---")

        # Start Live Telemetry Button
        start_sim_clicked = st.sidebar.button("🚀 Start Live Telemetry Stream", type="primary", use_container_width=True, key="btn_start_sim")

        # Resolve Active Encrypted Telemetry Payload
        active_enc_bytes = None
        active_enc_source = None

        if uploaded_enc is not None:
            active_enc_bytes = uploaded_enc.getvalue()
            active_enc_source = f"Uploaded File: {uploaded_enc.name}"
            st.session_state["active_enc_bytes"] = active_enc_bytes
            st.session_state["active_enc_name"] = uploaded_enc.name
        elif "active_enc_bytes" in st.session_state and st.session_state["active_enc_bytes"]:
            active_enc_bytes = st.session_state["active_enc_bytes"]
            active_enc_source = st.session_state.get("active_enc_name", "Converted Session Telemetry")
        elif os.path.exists("secure_telemetry.enc"):
            try:
                with open("secure_telemetry.enc", "rb") as ef:
                    active_enc_bytes = ef.read()
                active_enc_source = "System Payload ('secure_telemetry.enc')"
                st.session_state["active_enc_bytes"] = active_enc_bytes
                st.session_state["active_enc_name"] = active_enc_source
            except Exception:
                pass

        # Sidebar Payload Status Badge
        if active_enc_bytes:
            st.sidebar.markdown(f"""
            <div style="padding:10px; background:rgba(56,189,248,0.12); border:1px solid #38bdf8; border-radius:8px; margin-top:8px;">
                <small style="color:#38bdf8; font-weight:bold; font-family: 'Satoshi', sans-serif;">📄 TELEMETRY READY</small><br>
                <span style="color:#94a3b8; font-size:0.8rem;">Source: {active_enc_source}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.sidebar.markdown("""
            <div style="padding:10px; background:rgba(245,158,11,0.12); border:1px solid #f59e0b; border-radius:8px; margin-top:8px;">
                <small style="color:#fbbf24; font-weight:bold; font-family: 'Satoshi', sans-serif;">⚠️ NO .ENC FILE LOADED</small><br>
                <span style="color:#94a3b8; font-size:0.8rem;">Upload an .enc file above to begin</span>
            </div>
            """, unsafe_allow_html=True)

        # Key Resolution
        active_fernet = None
        key_source = None

        if 'uploaded_key_file' in locals() and uploaded_key_file is not None:
            try:
                active_fernet = Fernet(uploaded_key_file.getvalue().strip())
                key_source = "Manual Upload Override"
            except Exception:
                pass
        elif 'manual_key' in locals() and manual_key:
            try:
                active_fernet = Fernet(manual_key.strip().encode('utf-8'))
                key_source = "Manual Text Key Override"
            except Exception:
                pass
        elif system_fernet:
            active_fernet = system_fernet
            key_source = key_src_label

        if active_fernet:
            st.sidebar.markdown(f"""
            <div style="padding:10px; background:rgba(16,185,129,0.12); border:1px solid #10b981; border-radius:8px; margin-top:8px;">
                <small style="color:#34d399; font-weight:bold; font-family: 'Satoshi', sans-serif;">🔒 SYSTEM KEY CONNECTED</small><br>
                <span style="color:#94a3b8; font-size:0.8rem;">Source: {key_source}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.sidebar.markdown("""
            <div style="padding:10px; background:rgba(245,158,11,0.15); border:1px solid #f59e0b; border-radius:8px; margin-top:8px;">
                <small style="color:#fbbf24; font-weight:bold; font-family: 'Satoshi', sans-serif;">⚠️ ACCESS KEY MISSING</small>
            </div>
            """, unsafe_allow_html=True)

        # STRICT REQUIREMENT: Only run stream when Start button is clicked or explicit auto_start flag from Tab 1
        should_run = False
        if start_sim_clicked and (active_enc_bytes is not None):
            should_run = True
            st.session_state["auto_start"] = False
        elif st.session_state.get("auto_start", False) and (active_enc_bytes is not None):
            should_run = True
            st.session_state["auto_start"] = False

        if should_run:
            if active_fernet is None:
                st.markdown("""
                <div class="badge-warning-box">
                    <strong>⚠️ ACCESS KEY NOT FOUND ON SYSTEM:</strong><br>
                    Please convert your Excel flight data in Tab 1 to generate <code>uav_secret.key</code>.
                </div>
                """, unsafe_allow_html=True)
            else:
                try:
                    # Decrypt ONLY active uploaded or session converted bytes
                    decrypted_bytes = None
                    try:
                        decrypted_bytes = active_fernet.decrypt(active_enc_bytes)
                    except Exception:
                        if os.path.exists("uav_secret.key"):
                            try:
                                decrypted_bytes = Fernet(open("uav_secret.key", "rb").read().strip()).decrypt(active_enc_bytes)
                            except Exception:
                                pass
                
                    if decrypted_bytes is None:
                        st.error("🔑 Key mismatch! The uploaded .enc file was encrypted with a different key than your active access key. Please upload the matching .key file or convert your data in Tab 1.")
                        st.stop()

                    # Parse Telemetry Data
                    df_telemetry = pd.read_csv(io.BytesIO(decrypted_bytes))
                    df_telemetry = standardize_dataframe_columns(df_telemetry)

                    # Detect available sensors in file
                    sensor_detect = detect_available_sensors(df_telemetry)

                    # Synthesize virtual sensors if selected by user but missing in raw data
                    if enable_virtual_synthesis and active_aux_selected:
                        df_telemetry = synthesize_virtual_sensors(df_telemetry, active_aux_selected)

                    # Evaluate auxiliary health for active user-selected sensors
                    aux_health_results = evaluate_auxiliary_health(df_telemetry, active_aux_selected)
                    aux_metrics_json = json.dumps(aux_health_results) if aux_health_results else None

                    # Calculate a severity-weighted flight health score.
                    # AI anomalies and physical telemetry limit violations are
                    # weighted by severity instead of treating every record equally.
                    try:
                        total_records = len(df_telemetry)

                        max_rpm = float(df_telemetry["RPM"].max()) if "RPM" in df_telemetry.columns and not df_telemetry["RPM"].empty else 0.0
                        max_cht = float(df_telemetry["CHT"].max()) if "CHT" in df_telemetry.columns and not df_telemetry["CHT"].empty else 0.0
                        min_oil = float(df_telemetry["Oil_Pressure"].min()) if "Oil_Pressure" in df_telemetry.columns and not df_telemetry["Oil_Pressure"].empty else 0.0
                        max_oil = float(df_telemetry["Oil_Pressure"].max()) if "Oil_Pressure" in df_telemetry.columns and not df_telemetry["Oil_Pressure"].empty else 0.0

                        result_scans = run_ai_scan_batch(ai_model, df_telemetry)
                        anomaly_count = sum(
                            1 for scan in result_scans
                            if scan["status"] == "ANOMALY"
                        )

                        # Health scoring:
                        # AI anomalies are treated as evidence of unusual behavior,
                        # but they do NOT automatically mean the aircraft is unsafe.
                        # Engineering-limit violations carry more weight.
                        warning_events = 0
                        critical_events = 0

                        rpm_critical_events = 0
                        rpm_warning_events = 0
                        cht_critical_events = 0
                        cht_warning_events = 0
                        oil_critical_events = 0
                        oil_warning_events = 0

                        for idx, row in df_telemetry.iterrows():
                            severity = "NOMINAL"

                            rpm = float(row.get("RPM", 0))
                            cht = float(row.get("CHT", 0))
                            oil = float(row.get("Oil_Pressure", 0))

                            if rpm < 1000 or rpm > 6500:
                                severity = "CRITICAL"
                                rpm_critical_events += 1
                            elif rpm > 6000:
                                severity = "WARNING"
                                rpm_warning_events += 1

                            if cht > 200:
                                severity = "CRITICAL"
                                cht_critical_events += 1
                            elif cht > 190 and severity != "CRITICAL":
                                severity = "WARNING"
                                cht_warning_events += 1

                            if oil < 2.5 or oil > 6.5:
                                severity = "CRITICAL"
                                oil_critical_events += 1
                            elif (oil < 3.0 or oil > 5.5) and severity != "CRITICAL":
                                severity = "WARNING"
                                oil_warning_events += 1

                            if severity == "CRITICAL":
                                critical_events += 1
                            elif severity == "WARNING":
                                warning_events += 1

                        # Use event rates rather than a per-record penalty sum.
                        # This prevents 100% AI anomaly detection from incorrectly
                        # forcing the health score to 0%.
                        if total_records > 0:
                            ai_anomaly_rate = anomaly_count / total_records
                            warning_rate = warning_events / total_records
                            critical_rate = critical_events / total_records

                            # Maximum contributions:
                            # AI anomaly exposure       -> 10 points
                            # Engineering warnings     -> 20 points
                            # Engineering criticals    -> 50 points
                            ai_penalty = ai_anomaly_rate * 10.0
                            warning_penalty = warning_rate * 20.0
                            critical_penalty = critical_rate * 50.0

                            health_score = round(
                                max(
                                    0.0,
                                    100.0
                                    - ai_penalty
                                    - warning_penalty
                                    - critical_penalty
                                ),
                                2
                            )
                        else:
                            health_score = 0.0

                        # A flight with any engineering critical event must not be
                        # labelled HEALTHY even if its numerical score is high.
                        if critical_events > 0:
                            health_status = "CRITICAL" if health_score >= 50 else "DANGER"
                        elif warning_events > 0 or anomaly_count > 0:
                            health_status = "WARNING" if health_score >= 75 else "CRITICAL"
                        elif health_score >= 90:
                            health_status = "HEALTHY"
                        elif health_score >= 75:
                            health_status = "WARNING"
                        elif health_score >= 50:
                            health_status = "CRITICAL"
                        else:
                            health_status = "DANGER"

                        # Build human-readable reasons for the final score.
                        # These are shown in the post-flight report while the
                        # numeric result remains stored in flight_results.
                        health_reasons = []

                        if oil_critical_events > 0:
                            health_reasons.append(
                                f"Critical oil-pressure events: {oil_critical_events} "
                                f"records below 2.5 Bar."
                            )
                        elif oil_warning_events > 0:
                            health_reasons.append(
                                f"Oil-pressure warning events: {oil_warning_events} "
                                f"records outside the 3.0–5.5 Bar optimal range."
                            )

                        if cht_critical_events > 0:
                            health_reasons.append(
                                f"Critical CHT events: {cht_critical_events} "
                                f"records above 200°C."
                            )
                        elif cht_warning_events > 0:
                            health_reasons.append(
                                f"CHT warning events: {cht_warning_events} "
                                f"records above 190°C."
                            )

                        if rpm_critical_events > 0:
                            health_reasons.append(
                                f"Critical RPM events: {rpm_critical_events} "
                                f"records outside the 1,000–6,500 RPM critical envelope."
                            )
                        elif rpm_warning_events > 0:
                            health_reasons.append(
                                f"RPM warning events: {rpm_warning_events} "
                                f"records above 6,000 RPM."
                            )

                        if anomaly_count > 0:
                            health_reasons.append(
                                f"AI flagged {anomaly_count} of {total_records} "
                                f"records as statistically unusual; AI anomalies "
                                f"are not automatically treated as physical faults."
                            )

                        if not health_reasons:
                            health_reasons.append(
                                "No engineering-limit violations or AI anomalies were detected."
                            )

                        # Values are passed into the browser summary so the UI
                        # displays the same score that is stored in SQLite.
                        flight_health_summary = {
                            "score": health_score,
                            "status": health_status,
                            "warnings": warning_events,
                            "critical": critical_events,
                            "anomalies": anomaly_count,
                            "ai_anomaly_rate": round(
                                (anomaly_count / total_records) * 100.0, 1
                            ) if total_records > 0 else 0.0,
                            "warning_rate": round(
                                (warning_events / total_records) * 100.0, 1
                            ) if total_records > 0 else 0.0,
                            "critical_rate": round(
                                (critical_events / total_records) * 100.0, 1
                            ) if total_records > 0 else 0.0,
                            "reasons": health_reasons,
                            "rpm_critical_events": rpm_critical_events,
                            "rpm_warning_events": rpm_warning_events,
                            "cht_critical_events": cht_critical_events,
                            "cht_warning_events": cht_warning_events,
                            "oil_critical_events": oil_critical_events,
                            "oil_warning_events": oil_warning_events,
                            "max_rpm": max_rpm,
                            "max_cht": max_cht,
                            "min_oil": min_oil,
                            "max_oil": max_oil,
                            "total_records": total_records,
                            "auxiliary_subsystems": aux_health_results
                        }

                        # Store health summary in session state and persist to DB
                        st.session_state["last_flight_health_summary"] = flight_health_summary

                        # Save result to Neon DB
                        telemetry_file_id = st.session_state.get("last_database_file_id")
                        if telemetry_file_id is None and uploaded_enc is not None:
                            telemetry_file_id = get_telemetry_file_id(uploaded_enc.name)

                        if telemetry_file_id is not None:
                            try:
                                flight_result_id = save_flight_result(
                                    telemetry_file_id=telemetry_file_id,
                                    total_records=total_records,
                                    max_rpm=max_rpm,
                                    max_cht=max_cht,
                                    min_oil=min_oil,
                                    max_oil=max_oil,
                                    anomaly_count=anomaly_count,
                                    health_score=health_score,
                                    auxiliary_metrics=aux_metrics_json
                                )
                                st.session_state["last_flight_result_id"] = flight_result_id
                            except Exception as db_save_err:
                                st.warning(f"⚠️ Flight result could not be saved to DB: {db_save_err}")

                    except Exception as result_calc_error:
                        # Health calculation failed — keep monitor running
                        st.warning(f"⚠️ Health score calculation error: {result_calc_error}")

                    ai_scans = run_ai_scan_batch(ai_model, df_telemetry)
                
                    # Build JSON Payload for Standalone Native HTML5 Telemetry Renderer
                    telemetry_payload = []
                    for idx, row in df_telemetry.iterrows():
                        payload_entry = {
                            "time": float(row.get("Time", idx+1)),
                            "rpm": float(row.get("RPM", 0)),
                            "cht": float(row.get("CHT", 0)),
                            "oil": float(row.get("Oil_Pressure", 0)),
                            "alert_text": str(ai_scans[idx]["text"]),
                            "alert_theme": str(ai_scans[idx]["theme"]),
                            "status": str(ai_scans[idx]["status"])
                        }
                        for aux_k in active_aux_selected:
                            if aux_k in df_telemetry.columns:
                                payload_entry[aux_k.lower()] = float(row.get(aux_k, 0))
                        telemetry_payload.append(payload_entry)
                
                    payload_json_str = json.dumps(telemetry_payload)
                    delay_ms = int(playback_speed_val * 1000)
                    # Build JSON for the HTML5 component — always provide all required keys
                    _default_health = {
                        "score": 0, "status": "UNKNOWN", "warnings": 0, "critical": 0,
                        "anomalies": 0, "ai_anomaly_rate": 0.0, "warning_rate": 0.0,
                        "critical_rate": 0.0, "reasons": ["Health calculation unavailable."],
                        "rpm_critical_events": 0, "rpm_warning_events": 0,
                        "cht_critical_events": 0, "cht_warning_events": 0,
                        "oil_critical_events": 0, "oil_warning_events": 0,
                        "max_rpm": 0.0, "max_cht": 0.0, "min_oil": 0.0, "max_oil": 0.0,
                        "total_records": 0
                    }
                    flight_health_summary_json = json.dumps(
                        flight_health_summary if "flight_health_summary" in locals() else _default_health
                    )

                    # Dynamic auxiliary gauge cards & JS updates
                    aux_cards_html = ""
                    aux_tick_js = ""
                    if active_aux_selected:
                        aux_cards_html = f"""
                        <div style="margin: 18px 0 10px 0; display: flex; align-items: center; justify-content: space-between; border-top: 1px solid #1e293b; padding-top: 14px;">
                            <span style="font-family: 'Satoshi', sans-serif; font-size: 0.95rem; color: #38bdf8; letter-spacing: 1px; font-weight: 700;">
                                🧩 AUXILIARY SUBSYSTEMS & SENSOR SUITE
                            </span>
                            <span style="font-size: 0.8rem; color: #34d399; background: rgba(16,185,129,0.15); border: 1px solid #10b981; padding: 3px 10px; border-radius: 12px; font-family: 'Satoshi', sans-serif; font-weight: 700;">
                                ACTIVE: {len(active_aux_selected)} SENSORS
                            </span>
                        </div>
                        <div class="gauge-grid" style="grid-template-columns: repeat({min(len(active_aux_selected), 3)}, 1fr);">
                        """
                        for aux_k in active_aux_selected:
                            meta = AUXILIARY_SENSORS[aux_k]
                            field = aux_k.lower()
                            aux_cards_html += f"""
                            <div class="gauge-card">
                                <div class="gauge-title">{meta['name'].upper()}</div>
                                <svg class="gauge-svg" viewBox="0 0 200 120">
                                    <path class="gauge-bg-arc" d="M 20 100 A 80 80 0 0 1 180 100" />
                                    <path id="{field}-arc" class="gauge-fill-arc" d="M 20 100 A 80 80 0 0 1 180 100" stroke-dasharray="251.3" stroke-dashoffset="251.3" />
                                    <text x="15" y="115" class="gauge-unit-text">{meta['min_disp']}</text>
                                    <text x="185" y="115" class="gauge-unit-text" text-anchor="end">{meta['max_disp']}</text>
                                    <text id="{field}-val" x="100" y="85" class="gauge-val-text" text-anchor="middle">0</text>
                                    <text x="100" y="105" class="gauge-unit-text" text-anchor="middle">{meta['unit']}</text>
                                </svg>
                                <div id="{field}-pill" class="status-pill pill-normal">🟢 NOMINAL</div>
                                <div class="gauge-range-note">Safe: {meta['safe_min']} - {meta['safe_max']} {meta['unit']}</div>
                            </div>
                            """
                            aux_tick_js += f"""
                                if (item.{field} !== undefined) {{
                                    updateRadialGauge('{field}-arc', '{field}-val', '{field}-pill', item.{field}, {meta['min_disp']}, {meta['max_disp']}, {meta['safe_min']}, {meta['safe_max']}, '{meta['unit']}', '🟢 NOMINAL', '⚠️ OFF-NOMINAL', '🔴 LIMIT EXCEEDED');
                                }}
                            """
                        aux_cards_html += "</div>"

                    # Pure Native HTML5 / Canvas / SVG Telemetry Component (Sharp, Zero Blur, High-DPI Scaled)
                    html_code = f"""
                    <!DOCTYPE html>
                    <html>
                    <head>
                        <style>
                            @import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,600,700,900&display=swap');
                            body {{
                                background-color: transparent;
                                color: #e2e8f0;
                                font-family: 'Satoshi', sans-serif;
                                margin: 0;
                                padding: 0;
                                overflow-x: hidden;
                            }}
                        
                            /* Flight Status Banner */
                            #alert-banner {{
                                padding: 14px 20px;
                                border-radius: 12px;
                                font-family: 'Satoshi', sans-serif;
                                font-size: 1.1rem;
                                font-weight: 700;
                                text-align: center;
                                letter-spacing: 1px;
                                margin-bottom: 16px;
                                border: 1px solid #10b981;
                                background: #064e3b;
                                color: #34d399;
                            }}
                        
                            #alert-banner.alert-red {{
                                border-color: #ef4444;
                                background: #7f1d1d;
                                color: #f87171;
                            }}

                            #alert-banner.alert-complete {{
                                border-color: #38bdf8;
                                background: #1e3a8a;
                                color: #7dd3fc;
                            }}

                            /* Detailed Gauge Cards Grid */
                            .gauge-grid {{
                                display: grid;
                                grid-template-columns: 1fr 1fr 1fr;
                                gap: 16px;
                                margin-bottom: 16px;
                            }}

                            .gauge-card {{
                                background: #0f172a;
                                border: 1px solid #1e293b;
                                border-radius: 12px;
                                padding: 16px;
                                text-align: center;
                                position: relative;
                            }}

                            .gauge-title {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 0.95rem;
                                color: #38bdf8;
                                margin-bottom: 4px;
                                letter-spacing: 1px;
                            }}

                            .gauge-svg {{
                                width: 190px;
                                height: 110px;
                            }}

                            .gauge-bg-arc {{
                                fill: none;
                                stroke: #1e293b;
                                stroke-width: 14;
                                stroke-linecap: round;
                            }}

                            .gauge-fill-arc {{
                                fill: none;
                                stroke: #0284c7;
                                stroke-width: 14;
                                stroke-linecap: round;
                                transition: stroke-dashoffset 0.35s ease, stroke 0.35s ease;
                            }}

                            .gauge-val-text {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 1.8rem;
                                font-weight: 700;
                                fill: #ffffff;
                            }}

                            .gauge-unit-text {{
                                font-size: 0.85rem;
                                fill: #94a3b8;
                            }}

                            /* Detailed Status Pill & Range Note */
                            .status-pill {{
                                display: inline-block;
                                padding: 4px 12px;
                                border-radius: 12px;
                                font-family: 'Satoshi', sans-serif;
                                font-size: 0.75rem;
                                font-weight: 600;
                                margin-top: 4px;
                            }}

                            .pill-normal {{
                                background: rgba(16, 185, 129, 0.15);
                                border: 1px solid #10b981;
                                color: #34d399;
                            }}

                            .pill-alert {{
                                background: rgba(239, 68, 68, 0.25);
                                border: 1px solid #ef4444;
                                color: #f87171;
                            }}

                            .gauge-range-note {{
                                font-size: 0.8rem;
                                color: #64748b;
                                margin-top: 6px;
                            }}

                            /* Native HTML5 Canvas Chart Container */
                            .chart-container {{
                                position: relative;
                                background: #0f172a;
                                border: 1px solid #1e293b;
                                border-radius: 12px;
                                padding: 16px;
                                margin-bottom: 20px;
                            }}

                            .chart-header {{
                                display: flex;
                                justify-content: space-between;
                                align-items: center;
                                margin-bottom: 8px;
                            }}

                            .chart-title {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 1.05rem;
                                color: #38bdf8;
                            }}

                            .chart-legend {{
                                display: flex;
                                gap: 16px;
                                font-size: 0.9rem;
                            }}

                            .legend-item {{
                                display: flex;
                                align-items: center;
                                gap: 6px;
                            }}

                            .legend-dot {{
                                width: 10px;
                                height: 10px;
                                border-radius: 50%;
                            }}

                            /* Telemetry Tooltip */
                            #cyber-tooltip {{
                                position: absolute;
                                display: none;
                                pointer-events: none;
                                background: #0f172a;
                                border: 1px solid #38bdf8;
                                border-radius: 8px;
                                padding: 10px 14px;
                                font-family: 'Satoshi', sans-serif;
                                font-size: 0.9rem;
                                z-index: 100;
                                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.6);
                            }}

                            .tooltip-title {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 0.85rem;
                                color: #38bdf8;
                                border-bottom: 1px solid #1e293b;
                                padding-bottom: 4px;
                                margin-bottom: 6px;
                            }}

                            /* Control Bar */
                            .control-bar {{
                                display: flex;
                                justify-content: space-between;
                                align-items: center;
                                margin-bottom: 12px;
                            }}

                            .ctrl-btn {{
                                background: #0284c7;
                                border: 1px solid #38bdf8;
                                color: white;
                                padding: 8px 18px;
                                border-radius: 8px;
                                font-family: 'Satoshi', sans-serif;
                                font-weight: 600;
                                cursor: pointer;
                            }}

                            .ctrl-btn:hover {{
                                background: #0369a1;
                            }}

                            /* Flight Summary Section */
                            #flight-summary-box {{
                                display: none;
                                background: #0f172a;
                                border: 1px solid #38bdf8;
                                border-radius: 12px;
                                padding: 24px;
                                margin-top: 20px;
                            }}

                            .summary-header {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 1.3rem;
                                color: #38bdf8;
                                border-bottom: 1px solid #1e293b;
                                padding-bottom: 10px;
                                margin-bottom: 16px;
                                display: flex;
                                justify-content: space-between;
                                align-items: center;
                            }}

                            .summary-metrics-grid {{
                                display: grid;
                                grid-template-columns: repeat(4, 1fr);
                                gap: 16px;
                                margin-bottom: 20px;
                            }}

                            .sum-card {{
                                background: #1e293b;
                                border-radius: 8px;
                                padding: 14px;
                                border: 1px solid #334155;
                                text-align: center;
                            }}

                            .sum-val {{
                                font-family: 'Satoshi', sans-serif;
                                font-size: 1.4rem;
                                font-weight: 700;
                                color: #ffffff;
                                margin-top: 4px;
                            }}

                            .sum-lbl {{
                                font-size: 0.85rem;
                                color: #94a3b8;
                                text-transform: uppercase;
                            }}

                            .takeaways-box {{
                                background: #1e293b;
                                border: 1px solid #334155;
                                border-radius: 8px;
                                padding: 16px;
                            }}

                            .takeaway-item {{
                                margin-bottom: 10px;
                                font-size: 1rem;
                                line-height: 1.4;
                            }}
                        </style>
                    </head>
                    <body>
                        <div class="control-bar">
                            <div>
                                <button class="ctrl-btn" id="btn-play">⏸️ Pause</button>
                                <button class="ctrl-btn" id="btn-restart" style="background:#475569; border-color:#64748b;">🔄 Restart Stream</button>
                            </div>
                            <div style="font-family: 'Satoshi', sans-serif; color:#38bdf8; font-size:0.9rem;">
                                STREAM PROGRESS: <span id="time-display" style="color:#ffffff;">0</span> / <span id="total-display">0</span> records
                            </div>
                        </div>

                        <div id="alert-banner">✅ AI STATUS: Stream Active</div>

                        <!-- Detailed Dual-Bound Gauge Cards -->
                        <div class="gauge-grid">
                            <!-- RPM Gauge Card -->
                            <div class="gauge-card">
                                <div class="gauge-title">ENGINE SPEED</div>
                                <svg class="gauge-svg" viewBox="0 0 200 120">
                                    <path class="gauge-bg-arc" d="M 20 100 A 80 80 0 0 1 180 100" />
                                    <path id="rpm-arc" class="gauge-fill-arc" d="M 20 100 A 80 80 0 0 1 180 100" stroke-dasharray="251.3" stroke-dashoffset="251.3" />
                                    <text x="15" y="115" class="gauge-unit-text">0</text>
                                    <text x="185" y="115" class="gauge-unit-text" text-anchor="end">7.5k</text>
                                    <text id="rpm-val" x="100" y="85" class="gauge-val-text" text-anchor="middle">0</text>
                                    <text x="100" y="105" class="gauge-unit-text" text-anchor="middle">RPM</text>
                                </svg>
                                <div id="rpm-pill" class="status-pill pill-normal">🟢 NOMINAL SPEED</div>
                                <div class="gauge-range-note">Safe Envelope: 1,000 - 6,000 RPM</div>
                            </div>

                            <!-- CHT Temp Gauge Card -->
                            <div class="gauge-card">
                                <div class="gauge-title">CYLINDER HEAD TEMP</div>
                                <svg class="gauge-svg" viewBox="0 0 200 120">
                                    <path class="gauge-bg-arc" d="M 20 100 A 80 80 0 0 1 180 100" />
                                    <path id="cht-arc" class="gauge-fill-arc" d="M 20 100 A 80 80 0 0 1 180 100" stroke-dasharray="251.3" stroke-dashoffset="251.3" />
                                    <text x="15" y="115" class="gauge-unit-text">100°</text>
                                    <text x="185" y="115" class="gauge-unit-text" text-anchor="end">260°</text>
                                    <text id="cht-val" x="100" y="85" class="gauge-val-text" text-anchor="middle">0</text>
                                    <text x="100" y="105" class="gauge-unit-text" text-anchor="middle">°C</text>
                                </svg>
                                <div id="cht-pill" class="status-pill pill-normal">🟢 NORMAL TEMP</div>
                                <div class="gauge-range-note">Thermal Limit: 190 °C Max</div>
                            </div>

                            <!-- Oil Pressure Gauge Card -->
                            <div class="gauge-card">
                                <div class="gauge-title">OIL PRESSURE</div>
                                <svg class="gauge-svg" viewBox="0 0 200 120">
                                    <path class="gauge-bg-arc" d="M 20 100 A 80 80 0 0 1 180 100" />
                                    <path id="oil-arc" class="gauge-fill-arc" d="M 20 100 A 80 80 0 0 1 180 100" stroke-dasharray="251.3" stroke-dashoffset="251.3" />
                                    <text x="15" y="115" class="gauge-unit-text">0.0</text>
                                    <text x="185" y="115" class="gauge-unit-text" text-anchor="end">8.0</text>
                                    <text id="oil-val" x="100" y="85" class="gauge-val-text" text-anchor="middle">0.0</text>
                                    <text x="100" y="105" class="gauge-unit-text" text-anchor="middle">Bar</text>
                                </svg>
                                <div id="oil-pill" class="status-pill pill-normal">🟢 SAFE PRESSURE</div>
                                <div class="gauge-range-note">Optimal: 3.0 - 5.5 Bar</div>
                            </div>
                        </div>

                        {aux_cards_html}

                        <!-- Telemetry Trend Graph -->
                        <div class="chart-container">
                            <div class="chart-header">
                                <div class="chart-title">📈 LIVE THERMAL & OIL PRESSURE TRACKING</div>
                                <div class="chart-legend">
                                    <div class="legend-item">
                                        <div class="legend-dot" style="background:#38bdf8;"></div>
                                        <span>Cylinder Temp (°C) [Left Axis]</span>
                                    </div>
                                    <div class="legend-item">
                                        <div class="legend-dot" style="background:#34d399;"></div>
                                        <span>Oil Pressure (Bar) [Right Axis]</span>
                                    </div>
                                </div>
                            </div>
                            <canvas id="telemetryCanvas" width="900" height="220" style="width:100%; height:220px; display:block; cursor:crosshair;"></canvas>
                        
                            <!-- Telemetry Tooltip -->
                            <div id="cyber-tooltip">
                                <div class="tooltip-title" id="tt-time">⏱️ TIME: 0s</div>
                                <div style="color:#38bdf8;">🌡️ <strong>CHT Temp:</strong> <span id="tt-cht">0</span> °C</div>
                                <div style="color:#34d399;">🛢️ <strong>Oil Pressure:</strong> <span id="tt-oil">0.0</span> Bar</div>
                                <div style="color:#a855f7;">⚙️ <strong>Engine Speed:</strong> <span id="tt-rpm">0</span> RPM</div>
                                <div style="margin-top:4px; font-weight:bold;" id="tt-status">🛡️ STATUS: NOMINAL</div>
                            </div>
                        </div>

                        <!-- Post-Flight Mission Summary Dashboard -->
                        <div id="flight-summary-box">
                            <div class="summary-header">
                                <div>📋 FLIGHT MISSION SUMMARY REPORT</div>
                                <div style="font-size:0.9rem; color:#34d399;">STATUS: FLIGHT DEBRIEF COMPLETED</div>
                            </div>

                            <div class="summary-metrics-grid">
                                <div class="sum-card">
                                    <div class="sum-lbl">Total Records</div>
                                    <div class="sum-val" id="sum-records">0</div>
                                </div>
                                <div class="sum-card">
                                    <div class="sum-lbl">Peak RPM Speed</div>
                                    <div class="sum-val" id="sum-max-rpm" style="color:#38bdf8;">0 RPM</div>
                                </div>
                                <div class="sum-card">
                                    <div class="sum-lbl">Max Cylinder Temp</div>
                                    <div class="sum-val" id="sum-max-cht" style="color:#f87171;">0 °C</div>
                                </div>
                                <div class="sum-card">
                                    <div class="sum-lbl">AI Flight Health Score</div>
                                    <div class="sum-val" id="sum-health" style="color:#34d399;">100%</div>
                                </div>
                            </div>

                            <div class="takeaways-box">
                                <div style="font-family: 'Satoshi', sans-serif; color:#38bdf8; font-size:1rem; margin-bottom:10px;">📌 Flight Situation Highlights throughout Duration:</div>
                                <div id="sum-points-list"></div>
                            </div>
                        </div>

                        <script>
                            const rawPayload = {payload_json_str};
                            const delayMs = {delay_ms};
                            const totalArc = 251.3;

                            let index = 0;
                            let isPlaying = true;
                            let timer = null;

                            const chtHistory = [];
                            const oilHistory = [];
                            const rpmHistory = [];
                            const timeHistory = [];
                            const statusHistory = [];

                            document.getElementById('total-display').textContent = rawPayload.length;

                            const canvas = document.getElementById('telemetryCanvas');
                            const ctx = canvas.getContext('2d');
                            const tooltip = document.getElementById('cyber-tooltip');

                            // High-DPI Resolution Scaling for 100% Crisp Vector Sharpness
                            function setupHighDpiCanvas() {{
                                const dpr = window.devicePixelRatio || 1;
                                const rect = canvas.getBoundingClientRect();
                                canvas.width = rect.width * dpr;
                                canvas.height = rect.height * dpr;
                                ctx.scale(dpr, dpr);
                            }}
                            setupHighDpiCanvas();

                            let mouseX = -1;
                            let mouseY = -1;
                            let isHovering = false;

                            canvas.addEventListener('mousemove', (e) => {{
                                const rect = canvas.getBoundingClientRect();
                                mouseX = e.clientX - rect.left;
                                mouseY = e.clientY - rect.top;
                                isHovering = true;
                                drawCyberGraph();
                            }});

                            canvas.addEventListener('mouseleave', () => {{
                                isHovering = false;
                                mouseX = -1;
                                mouseY = -1;
                                tooltip.style.display = 'none';
                                drawCyberGraph();
                            }});

                            // DUAL-BOUND ALERT GAUGE EVALUATION
                            function updateRadialGauge(arcId, valId, pillId, val, minVal, maxVal, safeMin, safeMax, unit, normalTxt, lowAlertTxt, highAlertTxt) {{
                                const ratio = Math.min(Math.max((val - minVal) / (maxVal - minVal), 0), 1);
                                const offset = totalArc * (1 - ratio);
                                const arc = document.getElementById(arcId);
                                arc.style.strokeDashoffset = offset;
                            
                                const pill = document.getElementById(pillId);

                                if (val < safeMin) {{
                                    arc.style.stroke = "#ef4444";
                                    pill.className = 'status-pill pill-alert';
                                    pill.textContent = lowAlertTxt;
                                }} else if (val > safeMax) {{
                                    arc.style.stroke = "#ef4444";
                                    pill.className = 'status-pill pill-alert';
                                    pill.textContent = highAlertTxt;
                                }} else {{
                                    arc.style.stroke = "#0284c7";
                                    pill.className = 'status-pill pill-normal';
                                    pill.textContent = normalTxt;
                                }}

                                const displayVal = (val % 1 !== 0) ? val.toFixed(1) : Math.round(val);
                                document.getElementById(valId).textContent = displayVal;
                            }}

                            function drawCyberGraph() {{
                                const rect = canvas.getBoundingClientRect();
                                const width = rect.width;
                                const height = rect.height;
                                const paddingLeft = 45;
                                const paddingRight = 45;
                                const paddingTop = 25;
                                const paddingBottom = 30;

                                const graphW = width - paddingLeft - paddingRight;
                                const graphH = height - paddingTop - paddingBottom;

                                ctx.clearRect(0, 0, width, height);

                                // Crisp Grid Lines & Axes (Zero Shadow Blur)
                                ctx.lineWidth = 1;
                                ctx.font = '500 11px Satoshi, sans-serif';
                            
                                // Left Y-Axis (CHT: 100 to 260°C)
                                const chtTicks = [100, 140, 180, 220, 260];
                                for (let i = 0; i < chtTicks.length; i++) {{
                                    const val = chtTicks[i];
                                    const normY = (val - 100) / (260 - 100);
                                    const y = height - paddingBottom - (normY * graphH);

                                    ctx.strokeStyle = '#1e293b';
                                    ctx.beginPath();
                                    ctx.moveTo(paddingLeft, y);
                                    ctx.lineTo(width - paddingRight, y);
                                    ctx.stroke();

                                    ctx.fillStyle = '#38bdf8';
                                    ctx.textAlign = 'right';
                                    ctx.fillText(val + '°', paddingLeft - 8, y + 4);
                                }}

                                // Right Y-Axis (Oil: 0 to 8 Bar)
                                const oilTicks = [0.0, 2.0, 4.0, 6.0, 8.0];
                                for (let i = 0; i < oilTicks.length; i++) {{
                                    const val = oilTicks[i];
                                    const normY = val / 8.0;
                                    const y = height - paddingBottom - (normY * graphH);

                                    ctx.fillStyle = '#34d399';
                                    ctx.textAlign = 'left';
                                    ctx.fillText(val.toFixed(1) + 'B', width - paddingRight + 8, y + 4);
                                }}

                                // CHT Max Limit Line (190°C) - Crisp Dashed Line
                                const chtThreshY = height - paddingBottom - (((190 - 100) / (260 - 100)) * graphH);
                                ctx.strokeStyle = '#ef4444';
                                ctx.setLineDash([4, 4]);
                                ctx.beginPath();
                                ctx.moveTo(paddingLeft, chtThreshY);
                                ctx.lineTo(width - paddingRight, chtThreshY);
                                ctx.stroke();
                                ctx.fillStyle = '#ef4444';
                                ctx.textAlign = 'center';
                                ctx.fillText('MAX CHT 190°C', width / 2, chtThreshY - 4);
                                ctx.setLineDash([]);

                                if (chtHistory.length < 2) return;

                                const maxPoints = 30;
                                const pointsToDraw = chtHistory.slice(-maxPoints);
                                const oilToDraw = oilHistory.slice(-maxPoints);
                                const timesToDraw = timeHistory.slice(-maxPoints);
                                const rpmsToDraw = rpmHistory.slice(-maxPoints);
                                const statusToDraw = statusHistory.slice(-maxPoints);

                                const dx = graphW / (pointsToDraw.length - 1);

                                // CHT Line (Crisp Cyan Line, Zero Shadow Blur)
                                ctx.beginPath();
                                ctx.strokeStyle = '#38bdf8';
                                ctx.lineWidth = 2.5;

                                for (let i = 0; i < pointsToDraw.length; i++) {{
                                    const x = paddingLeft + (i * dx);
                                    const normY = (pointsToDraw[i] - 100) / (260 - 100);
                                    const y = height - paddingBottom - (normY * graphH);

                                    if (i === 0) ctx.moveTo(x, y);
                                    else ctx.lineTo(x, y);
                                }}
                                ctx.stroke();

                                // Oil Line (Crisp Emerald Line, Zero Shadow Blur)
                                ctx.beginPath();
                                ctx.strokeStyle = '#34d399';
                                ctx.lineWidth = 2.5;

                                for (let i = 0; i < oilToDraw.length; i++) {{
                                    const x = paddingLeft + (i * dx);
                                    const normY = oilToDraw[i] / 8.0;
                                    const y = height - paddingBottom - (normY * graphH);

                                    if (i === 0) ctx.moveTo(x, y);
                                    else ctx.lineTo(x, y);
                                }}
                                ctx.stroke();

                                // Interactive Sharp Cursor Tooltip
                                if (isHovering && mouseX >= paddingLeft && mouseX <= width - paddingRight) {{
                                    const relativeX = mouseX - paddingLeft;
                                    const hoverIdx = Math.min(Math.max(Math.round(relativeX / dx), 0), pointsToDraw.length - 1);
                                    const snapX = paddingLeft + (hoverIdx * dx);

                                    const hoveredCht = pointsToDraw[hoverIdx];
                                    const hoveredOil = oilToDraw[hoverIdx];
                                    const hoveredTime = timesToDraw[hoverIdx];
                                    const hoveredRpm = rpmsToDraw[hoverIdx];
                                    const hoveredStatus = statusToDraw[hoverIdx];

                                    const yCht = height - paddingBottom - (((hoveredCht - 100) / (260 - 100)) * graphH);
                                    const yOil = height - paddingBottom - ((hoveredOil / 8.0) * graphH);

                                    ctx.strokeStyle = '#38bdf8';
                                    ctx.setLineDash([3, 3]);
                                    ctx.lineWidth = 1;
                                    ctx.beginPath();
                                    ctx.moveTo(snapX, paddingTop);
                                    ctx.lineTo(snapX, height - paddingBottom);
                                    ctx.stroke();
                                    ctx.setLineDash([]);

                                    ctx.beginPath();
                                    ctx.arc(snapX, yCht, 5, 0, 2 * Math.PI);
                                    ctx.fillStyle = '#38bdf8';
                                    ctx.fill();
                                    ctx.strokeStyle = '#ffffff';
                                    ctx.lineWidth = 2;
                                    ctx.stroke();

                                    ctx.beginPath();
                                    ctx.arc(snapX, yOil, 5, 0, 2 * Math.PI);
                                    ctx.fillStyle = '#34d399';
                                    ctx.fill();
                                    ctx.strokeStyle = '#ffffff';
                                    ctx.lineWidth = 2;
                                    ctx.stroke();

                                    document.getElementById('tt-time').textContent = `⏱️ TIME: ${{hoveredTime}}s`;
                                    document.getElementById('tt-cht').textContent = hoveredCht.toFixed(1);
                                    document.getElementById('tt-oil').textContent = hoveredOil.toFixed(2);
                                    document.getElementById('tt-rpm').textContent = hoveredRpm;

                                    const ttStatusEl = document.getElementById('tt-status');
                                    if (hoveredStatus === 'ANOMALY') {{
                                        ttStatusEl.textContent = '🚨 STATUS: ANOMALY ALERT';
                                        ttStatusEl.style.color = '#ef4444';
                                    }} else {{
                                        ttStatusEl.textContent = '🛡️ STATUS: NOMINAL SAFE';
                                        ttStatusEl.style.color = '#34d399';
                                    }}

                                    tooltip.style.display = 'block';
                                    const tooltipX = Math.min(snapX + 15, width - 180);
                                    tooltip.style.left = tooltipX + 'px';
                                    tooltip.style.top = '50px';
                                }} else {{
                                    tooltip.style.display = 'none';
                                }}
                            }}

                            function renderPostFlightSummary() {{
                                let maxRpm = 0;
                                let maxCht = 0;
                                let minOil = 999;
                                let maxOil = 0;
                                let anomalyCount = 0;

                                for (let i = 0; i < rawPayload.length; i++) {{
                                    const item = rawPayload[i];
                                    if (item.rpm > maxRpm) maxRpm = item.rpm;
                                    if (item.cht > maxCht) maxCht = item.cht;
                                    if (item.oil < minOil) minOil = item.oil;
                                    if (item.oil > maxOil) maxOil = item.oil;
                                    if (item.status === 'ANOMALY') anomalyCount++;
                                }}

                                const healthSummary = {flight_health_summary_json};
                                const healthScore = healthSummary.score;
                                const healthStatus = healthSummary.status;

                                document.getElementById('sum-records').textContent = rawPayload.length;
                                document.getElementById('sum-max-rpm').textContent = maxRpm + ' RPM';
                                document.getElementById('sum-max-cht').textContent = maxCht.toFixed(1) + ' °C';
                                document.getElementById('sum-health').textContent = healthScore.toFixed(1) + '% • ' + healthStatus;

                                const listEl = document.getElementById('sum-points-list');
                                listEl.innerHTML = `
                                    <div class="takeaway-item">• <strong>Health Assessment:</strong> ${{healthStatus}} — the score combines statistical AI anomalies with engineering safety-limit violations.</div>
                                    <div class="takeaway-item">• <strong>AI Anomaly:</strong> a statistically unusual telemetry pattern. It is <strong>not automatically a physical fault</strong>.</div>
                                    <div class="takeaway-item">• <strong>Event Count:</strong> ${{healthSummary.anomalies}} AI anomalies, ${{healthSummary.warnings}} engineering warning events, and ${{healthSummary.critical}} engineering critical events.</div>
                                    <div class="takeaway-item">• <strong>AI Anomaly Rate:</strong> ${{healthSummary.ai_anomaly_rate}}% of telemetry records were flagged as unusual.</div>
                                    <div class="takeaway-item">• <strong>Engineering Critical Rates:</strong> Oil ${{healthSummary.oil_critical_events}} records, CHT ${{healthSummary.cht_critical_events}} records, RPM ${{healthSummary.rpm_critical_events}} records.</div>
                                    <div class="takeaway-item">• <strong>Why this score?</strong></div>
                                    <div style="margin-left:18px;">
                                        ${{healthSummary.reasons.map(reason => `<div class="takeaway-item">• ${{reason}}</div>`).join('')}}
                                    </div>
                                    <div class="takeaway-item">• <strong>Cruise Phase:</strong> Maintained nominal engine speeds (~5,200 RPM), steady thermal baseline (~165°C), and healthy oil pressure (~4.8 Bar).</div>
                                    ${{maxCht > 190 ? `<div class="takeaway-item" style="color:#f87171;">• <strong>Thermal Overshoot Detected:</strong> Cylinder Head Temperature peaked at <strong>${{maxCht.toFixed(1)}} °C</strong> exceeding the 190°C safe threshold.</div>` : '<div class="takeaway-item" style="color:#34d399;">• <strong>Thermal Control:</strong> Cylinder temperatures remained strictly within safe thresholds throughout flight.</div>'}}
                                    ${{minOil < 3.0 ? `<div class="takeaway-item" style="color:#f87171;">• <strong>Critical Oil Pressure Loss:</strong> Minimum oil pressure dropped to <strong>${{minOil.toFixed(2)}} Bar</strong> (below 3.0 Bar safe threshold), triggering real-time low-pressure alerts.</div>` : `<div class="takeaway-item" style="color:#34d399;">• <strong>Oil System Integrity:</strong> Oil pressure maintained safely between <strong>${{minOil.toFixed(2)}} Bar</strong> and <strong>${{maxOil.toFixed(2)}} Bar</strong>.</div>`}}
                                    ${{anomalyCount > 0 ? `<div class="takeaway-item" style="color:#fbbf24;">• <strong>AI Pattern Deviation:</strong> AI flagged <strong>${{anomalyCount}} telemetry records</strong> as statistically unusual. Review these records together with the engineering-limit checks before calling them physical faults.</div>` : '<div class="takeaway-item" style="color:#34d399;">• <strong>AI Baseline Match:</strong> No statistically unusual telemetry records were detected.</div>'}}
                                    ${{healthSummary.auxiliary_subsystems && Object.keys(healthSummary.auxiliary_subsystems).length > 0 ? `
                                        <div style="margin-top:14px; padding:12px 14px; background:#070a13; border-radius:8px; border:1px solid #38bdf8;">
                                            <div style="color:#38bdf8; font-weight:bold; margin-bottom:8px; font-family:'Satoshi', sans-serif; font-size:0.95rem;">🧩 AUXILIARY SUBSYSTEMS HEALTH ANALYSIS</div>
                                            ${{Object.entries(healthSummary.auxiliary_subsystems).map(([k, v]) => `
                                                <div class="takeaway-item">• <strong>${{v.name}} (${{v.unit}}):</strong> Mean: <strong>${{v.mean.toFixed(1)}}</strong> (Min: ${{v.min.toFixed(1)}}, Max: ${{v.max.toFixed(1)}}) — Subsystem Health: <span style="color:${{v.health_score >= 85 ? '#34d399' : (v.health_score >= 50 ? '#fbbf24' : '#f87171')}}; font-weight:bold;">${{v.health_score}}% [${{v.status}}]</span></div>
                                            `).join('')}}
                                        </div>
                                    ` : ''}}
                                `;

                                document.getElementById('flight-summary-box').style.display = 'block';
                            }}

                            function tick() {{
                                if (!isPlaying || rawPayload.length === 0) return;

                                const item = rawPayload[index];

                                // Update Time Display
                                document.getElementById('time-display').textContent = index + 1;

                                // Update Banner — keep base id styling; toggle alert class only
                                const banner = document.getElementById('alert-banner');
                                banner.textContent = item.alert_text;
                                if (item.alert_theme === 'red') {{
                                    banner.setAttribute('data-state', 'alert-red');
                                    banner.style.borderColor = '#ef4444';
                                    banner.style.background = '#7f1d1d';
                                    banner.style.color = '#f87171';
                                }} else {{
                                    banner.setAttribute('data-state', 'nominal');
                                    banner.style.borderColor = '#10b981';
                                    banner.style.background = '#064e3b';
                                    banner.style.color = '#34d399';
                                }}

                                // Update Detailed Dual-Bound Radial Gauges
                                updateRadialGauge('rpm-arc', 'rpm-val', 'rpm-pill', item.rpm, 0, 7500, 1000, 6000, 'RPM', '🟢 NOMINAL SPEED', '🔴 ENGINE STALL (LOW RPM)', '🔴 OVERSPEED ALERT');
                                updateRadialGauge('cht-arc', 'cht-val', 'cht-pill', item.cht, 100, 260, 100, 190, '°C', '🟢 NORMAL TEMP', '⚠️ COLD ENGINE', '🔴 OVERHEAT WARNING');
                                updateRadialGauge('oil-arc', 'oil-val', 'oil-pill', item.oil, 0.0, 8.0, 3.0, 5.5, 'Bar', '🟢 SAFE PRESSURE', '🔴 CRITICAL LOW OIL PRESSURE', '🔴 HIGH OIL PRESSURE');
                                {aux_tick_js}

                                // Push to History
                                chtHistory.push(item.cht);
                                oilHistory.push(item.oil);
                                rpmHistory.push(item.rpm);
                                timeHistory.push(item.time);
                                statusHistory.push(item.status);

                                // Redraw Telemetry Graph
                                drawCyberGraph();

                                // STOP WHEN ALL ENTRIES ARE DONE
                                if (index >= rawPayload.length - 1) {{
                                    isPlaying = false;
                                    clearInterval(timer);
                                    timer = null;

                                    const btnPlay = document.getElementById('btn-play');
                                    btnPlay.textContent = '✅ Stream Completed';
                                    btnPlay.style.background = '#10b981';
                                    btnPlay.disabled = true;

                                    // Completion banner state
                                    banner.setAttribute('data-state', 'complete');
                                    banner.style.borderColor = '#38bdf8';
                                    banner.style.background = '#1e3a8a';
                                    banner.style.color = '#7dd3fc';
                                    banner.textContent = '🏁 MISSION STREAM COMPLETED: All Telemetry Records Processed';

                                    renderPostFlightSummary();
                                    return;
                                }}

                                index++;
                            }}

                            function startTimer() {{
                                if (timer) clearInterval(timer);
                                timer = setInterval(tick, delayMs);
                            }}

                            document.getElementById('btn-play').onclick = () => {{
                                if (index >= rawPayload.length) return;
                                isPlaying = !isPlaying;
                                const btnPlay = document.getElementById('btn-play');
                                if (isPlaying) {{
                                    btnPlay.textContent = '⏸️ Pause';
                                    startTimer();  // Re-start interval when resuming
                                }} else {{
                                    btnPlay.textContent = '▶️ Resume';
                                    if (timer) {{
                                        clearInterval(timer);
                                        timer = null;
                                    }}
                                }}
                            }};

                            document.getElementById('btn-restart').onclick = () => {{
                                index = 0;
                                isPlaying = true;
                                chtHistory.length = 0;
                                oilHistory.length = 0;
                                rpmHistory.length = 0;
                                timeHistory.length = 0;
                                statusHistory.length = 0;
                                document.getElementById('flight-summary-box').style.display = 'none';
                                const btnPlay = document.getElementById('btn-play');
                                btnPlay.textContent = '⏸️ Pause';
                                btnPlay.style.background = '#0284c7';
                                btnPlay.disabled = false;
                                // Reset banner to default nominal state
                                const banner = document.getElementById('alert-banner');
                                banner.setAttribute('data-state', 'nominal');
                                banner.style.borderColor = '#10b981';
                                banner.style.background = '#064e3b';
                                banner.style.color = '#34d399';
                                banner.textContent = '✅ AI STATUS: Stream Active';
                                ctx.clearRect(0, 0, canvas.width, canvas.height);
                                tick();
                                startTimer();
                            }};

                            // Initial Tick & Start Loop
                            tick();
                            startTimer();
                        </script>
                    </body>
                    </html>
                    """

                    # Render Native HTML5 Canvas / SVG Telemetry Component
                    calc_height = 940 + (280 * ((len(active_aux_selected) + 2) // 3) if active_aux_selected else 0)
                    components.html(html_code, height=calc_height, scrolling=True)

                except Exception as e:
                    st.error(f"🔑 Decryption Failure: {str(e)}")

        else:
            # Standby View
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 40px;">
                <h2 style="color:#38bdf8; font-family: 'Satoshi', sans-serif;">📡 DIGITAL TWIN TELEMETRY STANDBY</h2>
                <p style="color:#94a3b8; font-size:1.1rem; max-width:600px; margin: 0 auto 20px auto;">
                    {'<span style="color:#34d399; font-weight:bold;">📄 Encrypted Telemetry Loaded!</span> Click <strong style="color:#38bdf8;">"🚀 Start Live Telemetry Stream"</strong> below or in the sidebar to launch monitoring.' if active_enc_bytes else 'Please upload an encrypted telemetry file (<code>.enc</code>) in the left sidebar (or convert an Excel file in <strong>Tab 1</strong>).'}
                </p>
                <div style="display:inline-block; padding:12px 24px; border-radius:12px; background:rgba(56,189,248,0.1); border:1px solid #38bdf8; color:#7dd3fc; font-family: 'Satoshi', sans-serif;">
                    {'✅ READY: CLICK START STREAM BELOW' if active_enc_bytes else '👈 AWAITING TELEMETRY FILE'}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if active_enc_bytes:
                st.markdown("<br>", unsafe_allow_html=True)
                c1, c2, c3 = st.columns([1, 2, 1])
                with c2:
                    if st.button("🚀 Start Live Telemetry Stream Now", type="primary", use_container_width=True, key="btn_start_sim_main"):
                        st.session_state["auto_start"] = True
                        st.rerun()

    # ══════════════════════════════════════════════════════════════════════
    # BRANCH B — Live UAV (MAVLink)
    # ══════════════════════════════════════════════════════════════════════
    elif st.session_state["telemetry_source"] == "live":

        from Live.mavlink_receiver import (
            STATUS_DISCONNECTED, STATUS_CONNECTING, STATUS_CONNECTED,
            STATUS_NO_TELEMETRY, STATUS_CONNECTION_ERROR, STATUS_CONNECTION_LOST
        )
        from Live.telemetry_source import MAVLinkTelemetrySource
        from Live.telemetry_normalizer import fields_for_ai

        # ── Sidebar: Connection Config ──────────────────────────────────
        st.sidebar.markdown("### 📡 Live MAVLink Connection")

        conn_type = st.sidebar.selectbox(
            "Connection Type",
            ["UDP", "TCP", "Serial/USB"],
            key="live_conn_type"
        )

        if conn_type == "UDP":
            conn_addr = st.sidebar.text_input("UDP Endpoint (host:port)", value="127.0.0.1:14550", key="live_udp_addr")
            baud_rate = 57600
        elif conn_type == "TCP":
            conn_addr = st.sidebar.text_input("TCP Host:Port", value="127.0.0.1:5760", key="live_tcp_addr")
            baud_rate = 57600
        else:
            try:
                import serial.tools.list_ports
                available_ports = [p.device for p in serial.tools.list_ports.comports()]
            except Exception:
                available_ports = []
            if available_ports:
                conn_addr = st.sidebar.selectbox("Serial Port", available_ports, key="live_serial_port")
            else:
                conn_addr = st.sidebar.text_input("Serial Port", value="COM3", key="live_serial_manual")
            baud_rate = st.sidebar.selectbox("Baud Rate", [57600, 115200, 9600, 38400], key="live_baud")

        # ── Connect / Disconnect buttons ────────────────────────────────
        btn_col1, btn_col2 = st.sidebar.columns(2)
        connect_clicked    = btn_col1.button("🔌 CONNECT",    type="primary", use_container_width=True, key="live_connect")
        disconnect_clicked = btn_col2.button("⏹ DISCONNECT", use_container_width=True, key="live_disconnect")

        live_update_rate = st.sidebar.slider("UI Update Rate (sec)", 1, 10, 2, key="live_update_rate")

        # ── Handle connect ──────────────────────────────────────────────
        if connect_clicked:
            # Stop previous receiver if any
            if st.session_state["live_receiver"] is not None:
                try:
                    old = st.session_state["live_receiver"]
                    # Close session
                    if st.session_state["live_session_id"]:
                        try:
                            close_live_session(
                                st.session_state["live_session_id"],
                                st.session_state["live_record_count"],
                                st.session_state["live_anomaly_count"],
                                0.0, "COMPLETED"
                            )
                        except Exception:
                            pass
                    old.disconnect()
                except Exception:
                    pass

            conn_str = build_live_conn_string(conn_type, conn_addr, baud_rate)
            receiver = MAVLinkTelemetrySource(conn_str, baud=int(baud_rate))
            receiver.connect()
            st.session_state["live_receiver"]     = receiver
            st.session_state["live_session_id"]   = None
            st.session_state["live_session_db_id"] = None
            st.session_state["live_records_buffer"] = []
            st.session_state["live_anomaly_count"] = 0
            st.session_state["live_record_count"]  = 0
            st.session_state["live_history"]       = []
            st.rerun()

        # ── Handle disconnect ───────────────────────────────────────────
        if disconnect_clicked and st.session_state["live_receiver"] is not None:
            try:
                if st.session_state["live_session_id"]:
                    close_live_session(
                        st.session_state["live_session_id"],
                        st.session_state["live_record_count"],
                        st.session_state["live_anomaly_count"],
                        0.0, "COMPLETED"
                    )
            except Exception:
                pass
            st.session_state["live_receiver"].disconnect()
            st.session_state["live_receiver"]     = None
            st.session_state["live_session_id"]   = None
            st.rerun()

        # ── Receiver state ──────────────────────────────────────────────
        receiver: MAVLinkTelemetrySource = st.session_state.get("live_receiver")
        raw_status = receiver.raw_status if receiver else STATUS_DISCONNECTED

        # ── Status badge (main panel) ───────────────────────────────────
        STATUS_COLORS = {
            STATUS_DISCONNECTED:     ("#64748b", "#1e293b",  "● DISCONNECTED"),
            STATUS_CONNECTING:       ("#f59e0b", "rgba(245,158,11,0.12)", "● CONNECTING..."),
            STATUS_CONNECTED:        ("#10b981", "rgba(16,185,129,0.12)", "● CONNECTED"),
            STATUS_NO_TELEMETRY:     ("#ef4444", "rgba(239,68,68,0.12)",  "● NO TELEMETRY DETECTED"),
            STATUS_CONNECTION_ERROR: ("#ef4444", "rgba(239,68,68,0.12)",  "● CONNECTION ERROR"),
            STATUS_CONNECTION_LOST:  ("#f59e0b", "rgba(245,158,11,0.12)", "⚠ CONNECTION LOST"),
        }
        s_color, s_bg, s_label = STATUS_COLORS.get(raw_status, ("#94a3b8", "#1e293b", raw_status))

        st.markdown(f"""
        <div class="glass-card" style="padding:20px 24px;">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;">
                <div>
                    <span style="font-family: 'Satoshi', sans-serif; color:#38bdf8; font-size:0.9rem; letter-spacing:1px;
                                 font-weight:700;">📡 LIVE MAVLink TELEMETRY</span>
                </div>
                <div style="padding:7px 20px; border-radius:20px; background:{s_bg};
                            border:1.5px solid {s_color}; font-family: 'Satoshi', sans-serif;
                            font-weight:700; font-size:0.9rem; color:{s_color};
                            white-space:nowrap;">
                    {s_label}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if receiver and raw_status == STATUS_CONNECTION_ERROR:
            st.error(f"❌ {receiver.error_message}")

        # ── When connected — show live metrics and run analysis ─────────
        if receiver and raw_status == STATUS_CONNECTED:

            # Create DB session on first connect
            if st.session_state["live_session_id"] is None:
                sid = f"LIVE-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
                st.session_state["live_session_id"] = sid
                try:
                    db_id = create_live_session(
                        session_id=sid,
                        conn_type=conn_type,
                        conn_address=conn_addr,
                        sys_id=receiver.sys_id,
                        comp_id=receiver.comp_id,
                        mavlink_ver=receiver.mavlink_version,
                    )
                    st.session_state["live_session_db_id"] = db_id
                except Exception:
                    pass

            # Update identity if newly available
            if receiver.sys_id and st.session_state["live_session_id"]:
                try:
                    update_live_session_identity(
                        st.session_state["live_session_id"],
                        receiver.sys_id, receiver.comp_id, receiver.mavlink_version
                    )
                except Exception:
                    pass

            # ── System Info panel ───────────────────────────────────────
            info_cols = st.columns(4)
            info_cols[0].metric("🔖 System ID",     str(receiver.sys_id   or "—"))
            info_cols[1].metric("🔧 Component ID",  str(receiver.comp_id   or "—"))
            info_cols[2].metric("📦 Packets/sec",   f"{receiver.packet_rate:.1f}")
            hb_ago = receiver.last_heartbeat_ago
            info_cols[3].metric("❤️ Last Heartbeat",
                                 f"{hb_ago:.1f}s ago" if hb_ago is not None else "—")

            st.markdown("---")

            # ── Get latest normalized record ────────────────────────────
            rec = receiver.get_latest()
            if rec is None:
                st.info("⏳ Waiting for telemetry packets...")
            else:
                rpm = rec.get("RPM")
                cht = rec.get("CHT")
                oil = rec.get("Oil_Pressure")
                alt = rec.get("altitude_m")
                spd = rec.get("airspeed_ms")
                bat = rec.get("battery_pct")
                thr = rec.get("throttle_pct")

                def fmt(v, unit="", decimals=1):
                    if v is None:
                        return "N/A"
                    return f"{v:.{decimals}f}{unit}"

                # ── ENGINE HEALTH metrics ───────────────────────────────
                st.markdown("""
                <div class="glass-card" style="padding:16px 20px;">
                    <span style="font-family: 'Satoshi', sans-serif; color:#38bdf8; font-size:0.9rem;
                                 font-weight:700; letter-spacing:1px;">✈️ ENGINE HEALTH — LIVE</span>
                </div>
                """, unsafe_allow_html=True)

                eng_cols = st.columns(4)
                eng_cols[0].metric("⚙️ Engine RPM",      fmt(rpm, " RPM", 0) if rpm else "N/A — unavailable")
                eng_cols[1].metric("🌡️ CHT",             fmt(cht, " °C") if cht else "N/A — unavailable")
                eng_cols[2].metric("🟢 Oil Pressure",    fmt(oil, " bar") if oil else "N/A — unavailable")
                eng_cols[3].metric("🔋 Battery",          fmt(bat, "%", 0) if bat else "N/A — unavailable")

                flight_cols = st.columns(4)
                flight_cols[0].metric("📍 Altitude",       fmt(alt, " m") if alt else "N/A")
                flight_cols[1].metric("💨 Airspeed",       fmt(spd, " m/s") if spd else "N/A")
                flight_cols[2].metric("🔧 Throttle",        fmt(thr, "%", 0) if thr else "N/A")
                flight_cols[3].metric("🛾 Flight Mode",     str(rec.get("flight_mode") or "N/A"))

                # ── AI + Engineering Analysis ───────────────────────────
                ai_fields = fields_for_ai(rec)
                ai_anomaly = False
                severity = "NOMINAL"
                violations = []

                if ai_fields is not None:
                    ai_anomaly = run_ai_single(ai_model, ai_fields["RPM"], ai_fields["CHT"], ai_fields["Oil_Pressure"])
                    severity, violations = engineering_check_single(rpm, cht, oil)

                    # ── Health score for this single packet ─────────────
                    ai_pen  = 10.0 if ai_anomaly else 0.0
                    eng_pen = 50.0 if severity == "CRITICAL" else (20.0 if severity == "WARNING" else 0.0)
                    pkt_health = max(0.0, round(100.0 - ai_pen - eng_pen, 1))

                    # Mark record for DB
                    rec["_health_score"]     = pkt_health
                    rec["_anomaly_detected"] = ai_anomaly or (severity != "NOMINAL")

                    # Rolling history (max 300 points ~ 5 min at 1/sec)
                    history = st.session_state["live_history"]
                    history.append({
                        "t":   rec["timestamp"],
                        "rpm": rpm, "cht": cht, "oil": oil,
                        "health": pkt_health
                    })
                    if len(history) > 300:
                        history.pop(0)
                    st.session_state["live_history"] = history

                    # Update session counters
                    st.session_state["live_record_count"] += 1
                    if ai_anomaly or severity != "NOMINAL":
                        st.session_state["live_anomaly_count"] += 1

                    # ── Status banner ───────────────────────────────────
                    st.markdown("---")
                    if severity == "CRITICAL" or (ai_anomaly and oil and oil < 2.5):
                        st.error(f"🔴 **ENGINE ANOMALY / CRITICAL** — Health: {pkt_health}%")
                    elif severity == "WARNING" or ai_anomaly:
                        st.warning(f"🟡 **WARNING** — Anomaly or limit exceedance detected. Health: {pkt_health}%")
                    else:
                        st.success(f"🟢 **NOMINAL** — All parameters within expected range. Health: {pkt_health}%")

                    # ── Violation details ────────────────────────────────
                    for v in violations:
                        st.markdown(f"""
                        <div style="padding:10px 16px; margin-bottom:8px; border-radius:8px;
                                    background:rgba(239,68,68,0.1); border:1px solid #ef4444;
                                    color:#fca5a5; font-family: 'Satoshi', sans-serif;
                                    {'background:rgba(245,158,11,0.1); border-color:#f59e0b; color:#fcd34d;' if v['severity']=='WARNING' else ''}">
                            <strong>{v['severity']}</strong> — {v['desc']}
                        </div>
                        """, unsafe_allow_html=True)
                        try:
                            save_live_anomaly(
                                st.session_state["live_session_id"],
                                v["parameter"], v["value"],
                                v.get("min"), v.get("max"),
                                v["severity"], v["type"], v["desc"]
                            )
                        except Exception:
                            pass

                    if ai_anomaly:
                        st.markdown("""
                        <div style="padding:10px 16px; border-radius:8px;
                                    background:rgba(239,68,68,0.08); border:1px solid #ef4444; color:#fca5a5;">
                            🧠 <strong>AI ANOMALY DETECTED</strong> —
                            Telemetry pattern is statistically unusual compared to the trained baseline.
                        </div>
                        """, unsafe_allow_html=True)
                        try:
                            save_live_anomaly(
                                st.session_state["live_session_id"],
                                "AI_MODEL", None, None, None,
                                "AI_ANOMALY", "AI",
                                "IsolationForest detected statistically unusual pattern."
                            )
                        except Exception:
                            pass

                    # ── Rolling charts ───────────────────────────────────
                    history_df = pd.DataFrame(st.session_state["live_history"])
                    if not history_df.empty:
                        st.markdown("### 📈 Live Telemetry Charts")
                        chart_cols = st.columns(2)
                        if "rpm" in history_df and history_df["rpm"].notna().any():
                            chart_cols[0].line_chart(history_df.set_index("t")["rpm"], height=180,
                                                     use_container_width=True)
                            chart_cols[0].caption("Engine RPM")
                        if "cht" in history_df and history_df["cht"].notna().any():
                            chart_cols[1].line_chart(history_df.set_index("t")["cht"], height=180,
                                                     use_container_width=True)
                            chart_cols[1].caption("CHT (°C)")
                        chart_cols2 = st.columns(2)
                        if "oil" in history_df and history_df["oil"].notna().any():
                            chart_cols2[0].line_chart(history_df.set_index("t")["oil"], height=180,
                                                      use_container_width=True)
                            chart_cols2[0].caption("Oil Pressure (bar)")
                        if "health" in history_df:
                            chart_cols2[1].line_chart(history_df.set_index("t")["health"], height=180,
                                                      use_container_width=True)
                            chart_cols2[1].caption("Health Score (%)")

                    # ── Batch DB write (every 10 records) ────────────────
                    st.session_state["live_records_buffer"].append(dict(rec))
                    if len(st.session_state["live_records_buffer"]) >= 10:
                        try:
                            save_live_telemetry_batch(
                                st.session_state["live_session_id"],
                                st.session_state["live_records_buffer"]
                            )
                            st.session_state["live_records_buffer"] = []
                        except Exception:
                            pass

                else:
                    st.info("🔍 AI analysis requires RPM, CHT, and Oil Pressure. "
                            "These parameters are not yet available from this telemetry source.")

            # ── Session stats in sidebar ────────────────────────────────
            st.sidebar.markdown(f"""
            <div style="padding:10px; background:rgba(16,185,129,0.12); border:1px solid #10b981;
                        border-radius:8px; margin-top:8px;">
                <small style="color:#34d399; font-weight:bold; font-family: 'Satoshi', sans-serif;">● LIVE SESSION</small><br>
                <span style="color:#94a3b8; font-size:0.78rem;">
                    Records: {st.session_state['live_record_count']}<br>
                    Anomalies: {st.session_state['live_anomaly_count']}<br>
                    Session: {st.session_state.get('live_session_id', 'Pending...')}
                </span>
            </div>
            """, unsafe_allow_html=True)

            # Auto-refresh every N seconds
            time.sleep(live_update_rate)
            st.rerun()

        elif raw_status == STATUS_NO_TELEMETRY:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:48px 32px;">
                <h2 style="color:#ef4444; font-family: 'Satoshi', sans-serif; margin-top:0;">🛘 NO TELEMETRY SOURCE DETECTED</h2>
                <p style="color:#94a3b8; max-width:560px; margin:0 auto 20px auto;">
                    No MAVLink heartbeat was received within the timeout period.
                    Ensure a compatible telemetry source is reachable at the configured endpoint.
                </p>
                <div style="color:#fbbf24; font-family: 'Satoshi', sans-serif; font-size:0.85rem;">
                    💡 For testing: run a MAVLink SITL simulator and forward to UDP 127.0.0.1:14550
                </div>
            </div>
            """, unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                if st.button("🔄 Retry Telemetry Connection", type="primary", use_container_width=True, key="btn_retry_live_main"):
                    conn_str = build_live_conn_string(conn_type, conn_addr, baud_rate)
                    receiver = MAVLinkTelemetrySource(conn_str, baud=int(baud_rate))
                    receiver.connect()
                    st.session_state["live_receiver"] = receiver
                    st.rerun()

        elif raw_status in (STATUS_CONNECTING, STATUS_DISCONNECTED):
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:48px 32px;">
                <h2 style="color:#38bdf8; font-family: 'Satoshi', sans-serif; margin-top:0;">📡 LIVE UAV MODE</h2>
                <p style="color:#94a3b8; max-width:560px; margin:0 auto 24px auto;">
                    Configure the connection type and endpoint in the left sidebar, then click
                    <strong style="color:#38bdf8;">CONNECT</strong>.
                </p>
                <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap;">
                    <div style="padding:12px 20px; border-radius:10px; background:rgba(56,189,248,0.08);
                                border:1px solid #38bdf8; color:#7dd3fc; font-family: 'Satoshi', sans-serif; font-size:0.85rem;">
                        📡 UDP: 127.0.0.1:14550
                    </div>
                    <div style="padding:12px 20px; border-radius:10px; background:rgba(56,189,248,0.08);
                                border:1px solid #38bdf8; color:#7dd3fc; font-family: 'Satoshi', sans-serif; font-size:0.85rem;">
                        🔌 TCP: 127.0.0.1:5760
                    </div>
                    <div style="padding:12px 20px; border-radius:10px; background:rgba(56,189,248,0.08);
                                border:1px solid #38bdf8; color:#7dd3fc; font-family: 'Satoshi', sans-serif; font-size:0.85rem;">
                        🔎 Serial: COM3 / /dev/ttyUSB0
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if raw_status == STATUS_DISCONNECTED:
                c1, c2, c3 = st.columns([1, 2, 1])
                with c2:
                    if st.button("🔌 Connect to Telemetry Endpoint", type="primary", use_container_width=True, key="btn_connect_live_main"):
                        conn_str = build_live_conn_string(conn_type, conn_addr, baud_rate)
                        receiver = MAVLinkTelemetrySource(conn_str, baud=int(baud_rate))
                        receiver.connect()
                        st.session_state["live_receiver"] = receiver
                        st.session_state["live_session_id"] = None
                        st.session_state["live_session_db_id"] = None
                        st.session_state["live_records_buffer"] = []
                        st.session_state["live_anomaly_count"] = 0
                        st.session_state["live_record_count"] = 0
                        st.session_state["live_history"] = []
                        st.rerun()
            elif raw_status == STATUS_CONNECTING:
                time.sleep(1)
                st.rerun()

# ==========================================
# 7. TAB 4: AI EARLY ENGINE FAILURE DETECTION & PREDICTION
# ==========================================
elif st.session_state["active_tab"] == "early_warning":
    render_early_warning_dashboard()