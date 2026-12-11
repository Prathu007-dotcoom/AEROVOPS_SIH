"""
Backend/api.py
==============
FastAPI REST API for the AI-based Early Engine Failure Detection & Prediction System.
Provides endpoints for:
- Live engine status and sensor streams
- Telemetry prediction & Explainable AI analysis
- Progressive simulation controls (start, stop, step, inject failure)
- Early warning alerts and aerospace maintenance recommendations
- Historical incident timeline and forensic root-cause analysis
- Dataset upload and quality validation
- Machine learning performance metrics (recall, FNR, ROC-AUC)
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.engine_configs import ENGINE_PROFILES, DEFAULT_PROFILE_NAME, get_engine_profile
from ml.preprocessing import DataQualityValidator
from ml.feature_engineering import FeatureEngineer
from ml.anomaly_detector import EngineAnomalyDetector
from ml.failure_classifier import EngineFailureClassifier
from ml.explainer import EngineExplainer
from services.early_warning_engine import EarlyWarningEngine
from services.simulator import EngineSimulator
from services.alert_manager import AlertManager
from services.historical_analyzer import HistoricalFailureAnalyzer

app = FastAPI(
    title="AeroHealth AI — Early Engine Failure Detection API",
    description="Continuous UAV & Aircraft Engine Prognostics, Anomaly Detection, and Trend Analysis REST API",
    version="2.0.0",
)

# CORS configuration for local web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Service Instances & State ---
current_profile_name = DEFAULT_PROFILE_NAME
engine_profile = get_engine_profile(current_profile_name)

feature_engineer = FeatureEngineer()
anomaly_detector = EngineAnomalyDetector()
failure_classifier = EngineFailureClassifier()

import joblib

# Load pretrained model artifacts if available
models_dir = PROJECT_ROOT / "models"
if (models_dir / "isolation_forest.pkl").exists():
    anomaly_detector.load(str(models_dir / "isolation_forest.pkl"))
if (models_dir / "failure_classifier.pkl").exists():
    failure_classifier.load(str(models_dir / "failure_classifier.pkl"))
if (models_dir / "feature_engineer.pkl").exists():
    feature_engineer = joblib.load(str(models_dir / "feature_engineer.pkl"))

# Base means for explainability
baseline_means = {k: v.get("nominal_min", 0.0) * 0.5 + v.get("nominal_max", 0.0) * 0.5 
                  for k, v in engine_profile["parameters"].items()}
explainer = EngineExplainer(healthy_means=baseline_means)

early_warning_engine = EarlyWarningEngine(engine_profile_name=current_profile_name)
simulator = EngineSimulator(engine_id="ENG-ROT-101", tick_rate_sec=1.0)
alert_manager = AlertManager()
historical_analyzer = HistoricalFailureAnalyzer()
data_validator = DataQualityValidator()

# In-memory buffer for simulated history
simulation_history: List[Dict[str, Any]] = []
MAX_HISTORY_BUFFER = 500


def analyze_sensor_dict(raw_data: Dict[str, Any]) -> Dict[str, Any]:
    """Unified pipeline: Preprocess -> Features -> Anomaly -> Classifier -> Early Warning -> XAI."""
    # 1. Feature Engineering using recent history window
    recent_raw = [r.get("sensor_data", r) for r in simulation_history[-30:]]
    features = feature_engineer.extract_single_record(raw_data, recent_raw)
    
    # 2. AI Anomaly Detection (Isolation Forest)
    is_anomaly, anomaly_score = anomaly_detector.predict_single(features)
    
    # 3. Failure Classification (Random Forest)
    clf_result = failure_classifier.predict_single(features)
    pred_failure = clf_result.get("predicted_failure", "NONE")
    fail_prob = clf_result.get("failure_probability", 0.0)
    
    # 4. Early Warning & Trend Engine
    ew_result = early_warning_engine.process_record(
        record=raw_data,
        ai_anomaly_flag=is_anomaly,
        ai_anomaly_score=anomaly_score,
        failure_prob=fail_prob,
        predicted_failure=pred_failure
    )
    
    # 5. Explainable AI Feature Attribution
    xai_explanation = explainer.explain(
        current_record=raw_data,
        predicted_failure=pred_failure,
        failure_prob=fail_prob
    )
    
    # 6. Check if Alerts need to be generated
    # From trend alerts
    for t_alert in ew_result.get("trend_alerts", []):
        alert_manager.create_alert(
            engine_id=raw_data.get("engine_id", "ENG-ROT-101"),
            parameter=t_alert["parameter"],
            current_value=raw_data.get(t_alert["parameter"], 0.0),
            baseline_value=baseline_means.get(t_alert["parameter"], 0.0),
            severity=t_alert["severity"],
            probable_cause=t_alert["message"],
        )
    
    # From threshold violations
    for v_alert in ew_result.get("active_violations", []):
        alert_manager.create_alert(
            engine_id=raw_data.get("engine_id", "ENG-ROT-101"),
            parameter=v_alert["parameter"],
            current_value=v_alert["value"],
            baseline_value=baseline_means.get(v_alert["parameter"], 0.0),
            severity=v_alert["severity"],
            probable_cause=v_alert["message"],
        )
    
    return {
        "is_anomaly": is_anomaly,
        "anomaly_score": round(float(anomaly_score), 4),
        "predicted_failure": pred_failure,
        "failure_probability": round(float(fail_prob), 4),
        "class_probabilities": clf_result.get("class_probabilities", {}),
        "health_score": ew_result["health_score"],
        "risk_level": ew_result["risk_level"],
        "persistent_anomaly": ew_result["persistent_anomaly"],
        "anomaly_streak": ew_result["anomaly_streak"],
        "trend_alerts": ew_result["trend_alerts"],
        "active_violations": ew_result["active_violations"],
        "xai": xai_explanation,
    }


# --- Request/Response Models ---

class TelemetryPayload(BaseModel):
    RPM: float = Field(..., description="Engine RPM")
    engine_temperature: float = Field(..., description="Cylinder head/coolant temp °C")
    oil_pressure: float = Field(..., description="Engine oil pressure in bar")
    oil_temperature: float = Field(..., description="Engine oil temp in °C")
    fuel_pressure: float = Field(..., description="Fuel rail pressure in bar")
    fuel_flow: float = Field(..., description="Fuel flow in L/h")
    EGT: float = Field(..., description="Exhaust gas temperature in °C")
    vibration: float = Field(..., description="Vibration in g RMS")
    throttle: float = Field(default=65.0, description="Throttle 0-100%")
    intake_pressure: float = Field(default=101.3, description="Manifold pressure in kPa")
    ambient_temperature: float = Field(default=20.0, description="Ambient temp in °C")
    ambient_pressure: float = Field(default=101.3, description="Ambient pressure in kPa")
    engine_id: Optional[str] = Field(default="ENG-ROT-101")
    operating_hours: Optional[float] = Field(default=250.0)

class InjectionPayload(BaseModel):
    failure_type: str = Field(..., description="OVERHEATING, LOW_OIL_PRESSURE, FUEL_SYSTEM, BEARING_VIBRATION, MISFIRE, or NONE")

class SelectProfilePayload(BaseModel):
    profile_name: str = Field(..., description="Configurable profile name")


# --- API Routes ---

@app.get("/")
def get_root():
    return {
        "service": "AI-Based Early Engine Failure Detection System",
        "status": "OPERATIONAL",
        "version": "2.0.0",
        "active_profile": current_profile_name,
        "docs_url": "/docs",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/api/engine/configs")
def list_engine_configs():
    """Return all configurable engine specifications, operating limits, and engineering baselines."""
    return {
        "active_profile": current_profile_name,
        "profiles": ENGINE_PROFILES
    }


@app.post("/api/engine/select")
def select_engine_profile(payload: SelectProfilePayload):
    """Switch the engine configuration profile and recompute operational boundaries."""
    global current_profile_name, engine_profile, baseline_means, explainer
    if payload.profile_name not in ENGINE_PROFILES:
        raise HTTPException(status_code=400, detail=f"Engine profile '{payload.profile_name}' not found.")
    
    current_profile_name = payload.profile_name
    engine_profile = get_engine_profile(current_profile_name)
    early_warning_engine.set_engine_profile(current_profile_name)
    
    baseline_means = {k: v.get("nominal_min", 0.0) * 0.5 + v.get("nominal_max", 0.0) * 0.5 
                      for k, v in engine_profile["parameters"].items()}
    explainer = EngineExplainer(healthy_means=baseline_means)
    
    return {
        "status": "SUCCESS",
        "selected_profile": current_profile_name,
        "engine_type": engine_profile.get("engine_type"),
        "rated_power_hp": engine_profile.get("rated_power_hp"),
    }


@app.get("/api/engine/status")
def get_engine_status():
    """Retrieve current operating state, health score, risk level, and latest sensor metrics."""
    if not simulation_history:
        # Step once to establish state
        step_simulation()
    
    latest = simulation_history[-1]
    return {
        "engine_id": simulator.engine_id,
        "profile_name": current_profile_name,
        "is_running": simulator.is_running,
        "active_injected_failure": simulator.active_failure,
        "failure_intensity": simulator.failure_intensity,
        "latest_telemetry": latest.get("sensor_data"),
        "analysis": latest.get("analysis"),
    }


@app.get("/api/sensors/history")
def get_sensor_history(limit: int = Query(default=60, ge=5, le=500)):
    """Retrieve rolling time-series buffer of sensor readings and risk metrics."""
    return {
        "count": min(len(simulation_history), limit),
        "history": simulation_history[-limit:]
    }


@app.post("/api/analysis/predict")
def predict_telemetry(payload: TelemetryPayload):
    """Directly analyze an incoming telemetry packet from any external source."""
    raw_data = payload.dict()
    analysis = analyze_sensor_dict(raw_data)
    return {
        "timestamp": datetime.utcnow().isoformat(),
        "engine_id": raw_data.get("engine_id"),
        "sensor_data": raw_data,
        "analysis": analysis
    }


@app.get("/api/alerts")
def get_alerts(limit: int = Query(default=15, ge=1, le=100)):
    """Retrieve actionable early warning alerts and maintenance recommendations."""
    return {
        "count": len(alert_manager.alerts_history),
        "alerts": alert_manager.get_recent_alerts(limit=limit)
    }


@app.post("/api/alerts/clear")
def clear_alerts():
    """Clear active alert queue."""
    alert_manager.clear()
    return {"status": "SUCCESS", "message": "Alert history cleared."}


@app.get("/api/failures/historical")
def get_historical_failures():
    """Retrieve catalog of analyzed past engine failures."""
    return {
        "incidents": historical_analyzer.get_all_incidents()
    }


@app.get("/api/failures/historical/{incident_id}")
def get_historical_failure_detail(incident_id: str):
    """Retrieve full progression timeline and root cause findings for a specific failure incident."""
    incident = historical_analyzer.get_incident_by_id(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")
    return incident


# --- Simulation Endpoints ---

@app.post("/api/simulation/start")
def start_simulation():
    """Start continuous engine telemetry simulation."""
    simulator.start()
    return {"status": "RUNNING", "engine_id": simulator.engine_id}


@app.post("/api/simulation/stop")
def stop_simulation():
    """Pause engine simulation."""
    simulator.stop()
    return {"status": "STOPPED", "engine_id": simulator.engine_id}


@app.post("/api/simulation/reset")
def reset_simulation():
    """Reset simulator to healthy baseline and clear alerts."""
    simulator.clear_failure()
    simulator.step_count = 0
    simulation_history.clear()
    alert_manager.clear()
    early_warning_engine.set_engine_profile(current_profile_name)
    return {"status": "RESET", "message": "Simulation and alert history reset to baseline."}


@app.post("/api/simulation/step")
def step_simulation():
    """Advance simulation by 1 step, calculate physics, ML predictions, and return result."""
    sensor_packet = simulator.step()
    analysis = analyze_sensor_dict(sensor_packet)
    
    record = {
        "timestamp": datetime.utcnow().strftime("%H:%M:%S"),
        "sensor_data": sensor_packet,
        "analysis": analysis,
    }
    
    simulation_history.append(record)
    if len(simulation_history) > MAX_HISTORY_BUFFER:
        simulation_history.pop(0)
    
    return record


@app.post("/api/simulation/inject_failure")
def inject_failure(payload: InjectionPayload):
    """
    Inject progressive degradation failure into live simulation.
    Options: OVERHEATING, LOW_OIL_PRESSURE, FUEL_SYSTEM, BEARING_VIBRATION, MISFIRE, NONE
    """
    valid_types = ["NONE", "OVERHEATING", "LOW_OIL_PRESSURE", "FUEL_SYSTEM", "BEARING_VIBRATION", "MISFIRE"]
    req_type = payload.failure_type.upper()
    if req_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid failure type '{payload.failure_type}'. Supported: {', '.join(valid_types)}"
        )
    
    if req_type == "NONE":
        simulator.clear_failure()
        return {"status": "CLEARED", "active_failure": "NONE"}
    else:
        simulator.inject_failure(req_type)
        return {
            "status": "INJECTED",
            "active_failure": req_type,
            "message": f"Fault '{req_type}' progressively initiated. Trends will escalate over subsequent ticks."
        }


# --- Model Evaluation & Dataset Upload ---

@app.get("/api/models/evaluation")
def get_model_evaluation():
    """Retrieve model evaluation metrics emphasizing Recall and False Negative Rate."""
    eval_file = PROJECT_ROOT / "models" / "evaluation_report.json"
    if eval_file.exists():
        import json
        with open(eval_file, "r") as f:
            return json.load(f)
    return {
        "status": "UNAVAILABLE",
        "message": "Evaluation report file not found. Run 'python ml/evaluate.py' to generate."
    }


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload and validate external engine CSV dataset using DataQualityValidator."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV datasets are accepted.")
    
    import io
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
        quality_report = data_validator.validate_dataframe(df)
        clean_df = data_validator.clean_dataframe(df)
        return {
            "filename": file.filename,
            "raw_rows": len(df),
            "clean_rows": len(clean_df),
            "quality_report": quality_report,
            "columns": list(df.columns)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
