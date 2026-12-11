"""
tests/test_api.py
=================
Automated unit tests for FastAPI REST endpoints:
- Engine status & configuration
- Real-time simulation stepping & continuous run
- Progressive failure injection
- Alert retrieval & clearing
- Historical failure forensic drilldown
"""

import pytest
from fastapi.testclient import TestClient
from Backend.api import app

client = TestClient(app)


def test_api_root():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "OPERATIONAL"


def test_engine_configs():
    resp = client.get("/api/engine/configs")
    assert resp.status_code == 200
    data = resp.json()
    assert "Rotax 914 F (Turbo UAV)" in data["profiles"]
    assert "Generic MALE UAV Heavy Fuel (HFE-180)" in data["profiles"]


def test_simulation_step():
    resp = client.post("/api/simulation/step")
    assert resp.status_code == 200
    data = resp.json()
    assert "sensor_data" in data
    assert "analysis" in data
    assert "health_score" in data["analysis"]
    assert "risk_level" in data["analysis"]


def test_failure_injection():
    # Reset first
    client.post("/api/simulation/reset")
    
    # Inject Low Oil Pressure
    resp = client.post("/api/simulation/inject_failure", json={"failure_type": "LOW_OIL_PRESSURE"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "INJECTED"
    
    # Step 12 times to allow degradation to escalate
    for _ in range(12):
        client.post("/api/simulation/step")
    
    status_resp = client.get("/api/engine/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    
    # After 12 steps of oil collapse, risk must be HIGH_RISK or CRITICAL
    assert status["analysis"]["risk_level"] in ("HIGH_RISK", "CRITICAL")
    assert status["analysis"]["predicted_failure"] == "LOW_OIL_PRESSURE"


def test_alerts_endpoints():
    alerts_resp = client.get("/api/alerts")
    assert alerts_resp.status_code == 200
    assert "alerts" in alerts_resp.json()
    
    clear_resp = client.post("/api/alerts/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["status"] == "SUCCESS"


def test_historical_incidents():
    list_resp = client.get("/api/failures/historical")
    assert list_resp.status_code == 200
    incidents = list_resp.json()["incidents"]
    assert len(incidents) >= 3
    
    first_id = incidents[0]["incident_id"]
    detail_resp = client.get(f"/api/failures/historical/{first_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert "timeline" in detail
    assert "root_cause_finding" in detail
    assert "preventative_action" in detail
