# AeroHealth AI — Early Engine Failure Detection & Prediction System

An aerospace-grade predictive health and early failure detection platform for aircraft and UAV engines. The system continuously analyzes high-frequency sensor telemetry to detect abnormal behavior and progressive degradation **before catastrophic mechanical failure occurs**.

---

## 🛫 Key Capabilities

- **12 Primary Sensor Parameters**:
  1. Engine RPM (`RPM`)
  2. Engine Temperature / CHT (`engine_temperature` in °C)
  3. Oil Pressure (`oil_pressure` in bar)
  4. Oil Temperature (`oil_temperature` in °C)
  5. Fuel Pressure (`fuel_pressure` in bar)
  6. Fuel Flow Rate (`fuel_flow` in L/h)
  7. Exhaust Gas Temperature (`EGT` in °C)
  8. Vibration (`vibration` in g RMS)
  9. Throttle Command (`throttle` in %)
  10. Manifold / Boost Pressure (`intake_pressure` in kPa)
  11. Ambient Temperature (`ambient_temperature` in °C)
  12. Ambient Pressure (`ambient_pressure` in kPa)

- **Configurable Engine Limit Envelopes**:
  Engine limits are architecture-dependent and configurable (e.g., **Rotax 914 F Turbo**, **HFE-180 Heavy Fuel / Compression Ignition**, **Lycoming O-360**). No single hardcoded universal limit is assumed.

- **Dual-Layer AI/ML Pipeline**:
  - **Unsupervised Anomaly Detection**: Isolation Forest trained on healthy engine operations to learn multi-dimensional baseline envelopes.
  - **Supervised Failure Classifier**: Balanced Random Forest with Logistic Regression baseline classifying 5 degradation modes:
    - `OVERHEATING`
    - `LOW_OIL_PRESSURE`
    - `FUEL_SYSTEM`
    - `BEARING_VIBRATION`
    - `MISFIRE`
  - **Safety Metric Focus**: Prioritizes **Recall (99.67%)** and minimizes **False Negative Rate (0.33%)** with ROC-AUC of **0.9981**.

- **Early Warning & Trend Slope Engine**:
  - Detects progressive degradation before hard limits breach (e.g., $90 \to 92 \to 95 \to 98 \to 102^\circ\text{C}$).
  - Multi-tick sliding-window linear regression slope analysis.
  - Persistence debouncing filter to eliminate false alarms from isolated sensor noise spikes.
  - Continuous Health Score ($0 - 100\%$) and 4-tier risk classification: `NORMAL`, `EARLY WARNING`, `HIGH RISK`, `CRITICAL`.

- **Live Simulation & Progressive Fault Injection Deck**:
  - "START ENGINE SIMULATION", step controls, continuous execution.
  - Progressive fault injection ramping smoothly from subtle anomaly to severe degradation.

- **Explainable AI (XAI)**:
  - Natural language diagnostic reasoning explaining trend drivers.
  - Parameter percentage deviation attribution relative to healthy baseline.

- **Actionable Maintenance Alerts & Incident Timeline**:
  - Contextual alerts with immediate maintenance actions (e.g. check oil relief valve, propeller balancing, injector spray).
  - Historical failure forensic reconstruction:
    $$\text{NORMAL} \longrightarrow \text{MINOR DEVIATION} \longrightarrow \text{ANOMALY} \longrightarrow \text{DEGRADATION} \longrightarrow \text{HIGH RISK} \longrightarrow \text{FAILURE}$$

---

## 📂 Project Architecture

```text
2nd main code/
├── Backend/
│   ├── api.py                    # FastAPI REST API (21 endpoints)
│   └── database_service.py       # PostgreSQL/Neon DB integration
├── Frontend/
│   ├── app.py                    # Unified Streamlit UI (Encryption, Live UAV, Early Warning)
│   └── early_warning_dashboard.py# Standalone Prognostics Cockpit & Plotly Visualizer
├── data/
│   ├── engine_configs.py         # Configurable engine limits & specs
│   ├── dataset_generator.py      # 12,000-sample realistic degradation generator
│   └── synthetic_engine_data.csv # Synthetic telemetry dataset
├── ml/
│   ├── preprocessing.py          # DataQualityValidator (dropouts, missing, noise)
│   ├── feature_engineering.py    # FeatureEngineer (rolling stats, derivatives, ratios)
│   ├── anomaly_detector.py       # EngineAnomalyDetector (Isolation Forest)
│   ├── failure_classifier.py     # EngineFailureClassifier (Random Forest + Logistic Reg)
│   ├── explainer.py              # EngineExplainer (XAI feature attribution)
│   ├── train.py                  # End-to-end training pipeline
│   └── evaluate.py               # Evaluation report generator
├── models/
│   ├── isolation_forest.pkl      # Pre-trained anomaly detector
│   ├── failure_classifier.pkl    # Pre-trained failure classifier
│   ├── feature_engineer.pkl      # Pre-trained feature extractor
│   └── evaluation_report.json    # Safety & recall evaluation metrics
├── services/
│   ├── early_warning_engine.py   # Trend slope & persistence engine
│   ├── simulator.py              # Dynamic engine physics & fault injection
│   ├── alert_manager.py          # Early warning alerts & recommendations
│   └── historical_analyzer.py    # Forensic root cause & timeline analyzer
├── tests/
│   ├── test_preprocessing.py     # Data quality unit tests
│   ├── test_feature_engineering.py # Feature extraction unit tests
│   ├── test_early_warning.py     # Trend slope & debounce unit tests
│   ├── test_models.py            # ML model & metric verification tests
│   └── test_api.py               # FastAPI REST endpoint integration tests
├── requirements.txt
└── README.md
```

---

## 🚀 Execution & Quickstart

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Launch FastAPI REST Server
```powershell
python -m uvicorn Backend.api:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger API documentation will be available at:
👉 `http://127.0.0.1:8000/docs`

### 3. Launch the Interactive Dashboard
You can run the unified application or the dedicated Early Warning dashboard:

**Option A: Unified Dashboard (All Modes)**
```powershell
python -m streamlit run Frontend/app.py
```
*(Select the **⚡ AI Early Engine Failure** tab in the top navigation bar).*

**Option B: Standalone Prognostics Cockpit**
```powershell
python -m streamlit run Frontend/early_warning_dashboard.py
```

### 4. Run the Automated Test Suite
Execute the test suite verifying data quality, feature engineering, trend detection, models, and REST endpoints:
```powershell
python -m pytest tests -v
```

---

## 📊 Model Performance & Safety Report

Evaluation on 3,000 holdout records from `models/evaluation_report.json`:

| Metric | Score | Safety Relevance |
|---|---|---|
| **Recall (Sensitivity)** | **99.67%** | Missing a dangerous engine failure is virtually eliminated ($>99.6\%$) |
| **False Negative Rate (FNR)** | **0.33%** | Missed impending failures minimized to $0.33\%$ |
| **ROC-AUC Score** | **0.9981** | Exceptional separation between normal and degraded engine regimes |
| **Accuracy** | **94.63%** | High overall fidelity across all 6 operating classes |
| **F1-Score** | **0.9369** | Harmonious precision/recall trade-off |

---

## 📡 REST API Summary

- `GET /` — Service status and active engine profile.
- `GET /api/engine/configs` — Available engine limits and manufacturer profiles.
- `POST /api/engine/select` — Select engine specification profile.
- `GET /api/engine/status` — Live health score, operating risk level, and sensor values.
- `GET /api/sensors/history` — Rolling time-series sensor buffer.
- `POST /api/analysis/predict` — Ingest external discrete telemetry packet and return XAI diagnosis.
- `POST /api/simulation/start` & `stop` & `reset` — Engine background simulation controls.
- `POST /api/simulation/step` — Advance simulation tick and compute real-time physics & prognosis.
- `POST /api/simulation/inject_failure` — Inject progressive fault (`OVERHEATING`, `LOW_OIL_PRESSURE`, `FUEL_SYSTEM`, `BEARING_VIBRATION`, `MISFIRE`).
- `GET /api/alerts` & `POST /api/alerts/clear` — Active maintenance alerts and recommended actions.
- `GET /api/failures/historical` — Forensic incident archive and lead-time timeline.
- `GET /api/models/evaluation` — Full recall, precision, and confusion matrix report.
- `POST /api/dataset/upload` — Upload CSV and run DataQualityValidator.

---

## ⚠️ Engineering & Safety Notice

This software is an AI-assisted decision-support prototype. Data generated for testing is synthetic and clearly labeled. Recommendations advise physical inspection rather than automatically declaring an engine airworthy. Configurable thresholds must be calibrated against certified airframe maintenance manuals.
