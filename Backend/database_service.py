"""
database_service.py
====================
All database read/write operations.

Section A  — existing Excel/flight-result functions (UNCHANGED)
Section B  — new live-session functions
"""

from datetime import datetime
from Database.database import SessionLocal
from Database.models import (
    TelemetryFile,
    FlightResult,
    LiveSession,
    LiveTelemetryRecord,
    LiveAnomaly,
)


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION A — Excel / flight-result functions (existing, unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def save_telemetry_file(
    original_filename: str,
    encrypted_filename: str,
    file_size: int,
    encryption_method: str = "Fernet",
    status: str = "Encrypted"
) -> int:
    """Insert a new TelemetryFile record and return its database ID."""
    db = SessionLocal()
    try:
        record = TelemetryFile(
            original_filename=original_filename,
            encrypted_filename=encrypted_filename,
            file_size=file_size,
            encryption_method=encryption_method,
            status=status,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def save_flight_result(
    telemetry_file_id: int,
    total_records: int,
    max_rpm: float,
    max_cht: float,
    min_oil: float,
    max_oil: float,
    anomaly_count: int,
    health_score: float,
    auxiliary_metrics: str = None,
) -> int:
    """
    Upsert a FlightResult for the given telemetry file.
    If a result row already exists for that file it is updated in-place.
    """
    db = SessionLocal()
    try:
        result = (
            db.query(FlightResult)
            .filter(FlightResult.telemetry_file_id == telemetry_file_id)
            .order_by(FlightResult.id.desc())
            .first()
        )

        if result is None:
            result = FlightResult(telemetry_file_id=telemetry_file_id)
            db.add(result)

        result.total_records = total_records
        result.max_rpm       = max_rpm
        result.max_cht       = max_cht
        result.min_oil       = min_oil
        result.max_oil       = max_oil
        result.anomaly_count = anomaly_count
        result.health_score  = health_score
        if auxiliary_metrics is not None:
            result.auxiliary_metrics = auxiliary_metrics

        db.commit()
        db.refresh(result)
        return result.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_telemetry_file_id(encrypted_filename: str):
    """Return the database ID for an existing encrypted file, or None."""
    db = SessionLocal()
    try:
        record = (
            db.query(TelemetryFile)
            .filter(TelemetryFile.encrypted_filename == encrypted_filename)
            .order_by(TelemetryFile.id.desc())
            .first()
        )
        return record.id if record else None
    finally:
        db.close()


def get_all_flight_history():
    """
    Return all (TelemetryFile, FlightResult) pairs ordered newest-first.
    FlightResult may be None for files that have not been analysed yet.
    """
    db = SessionLocal()
    try:
        return (
            db.query(TelemetryFile, FlightResult)
            .outerjoin(
                FlightResult,
                TelemetryFile.id == FlightResult.telemetry_file_id,
            )
            .order_by(TelemetryFile.id.desc(), FlightResult.id.desc())
            .all()
        )
    finally:
        db.close()


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION B — Live session functions (new)
# ═══════════════════════════════════════════════════════════════════════════

def create_live_session(
    session_id: str,
    conn_type: str,
    conn_address: str,
    sys_id: int = None,
    comp_id: int = None,
    mavlink_ver: int = None,
) -> int:
    """Create a new LiveSession row and return its DB id."""
    db = SessionLocal()
    try:
        session = LiveSession(
            session_id=session_id,
            source="MAVLink",
            conn_type=conn_type,
            conn_address=conn_address,
            sys_id=sys_id,
            comp_id=comp_id,
            mavlink_ver=mavlink_ver,
            status="ACTIVE",
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        return session.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def update_live_session_identity(
    session_id: str,
    sys_id: int,
    comp_id: int,
    mavlink_ver: int,
):
    """Update system identity fields once heartbeat is confirmed."""
    db = SessionLocal()
    try:
        row = (
            db.query(LiveSession)
            .filter(LiveSession.session_id == session_id)
            .first()
        )
        if row:
            row.sys_id      = sys_id
            row.comp_id     = comp_id
            row.mavlink_ver = mavlink_ver
            db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def save_live_telemetry_batch(session_id: str, records: list):
    """
    Bulk-insert a list of normalized telemetry dicts for a live session.
    Each dict uses project-standard field names (RPM, CHT, Oil_Pressure, …).
    Silently skips on error to keep live streaming uninterrupted.
    """
    if not records:
        return
    db = SessionLocal()
    try:
        rows = []
        for rec in records:
            rows.append(LiveTelemetryRecord(
                session_id=session_id,
                engine_rpm      = rec.get("RPM"),
                cht             = rec.get("CHT"),
                oil_pressure    = rec.get("Oil_Pressure"),
                altitude_m      = rec.get("altitude_m"),
                airspeed_ms     = rec.get("airspeed_ms"),
                groundspeed_ms  = rec.get("groundspeed_ms"),
                heading_deg     = rec.get("heading_deg"),
                lat             = rec.get("lat"),
                lon             = rec.get("lon"),
                battery_voltage = rec.get("battery_voltage"),
                battery_current = rec.get("battery_current"),
                battery_pct     = rec.get("battery_pct"),
                throttle_pct    = rec.get("throttle_pct"),
                flight_mode     = rec.get("flight_mode"),
                vibe_x          = rec.get("vibe_x"),
                vibe_y          = rec.get("vibe_y"),
                vibe_z          = rec.get("vibe_z"),
                health_score    = rec.get("_health_score"),
                anomaly_detected= bool(rec.get("_anomaly_detected", False)),
            ))
        db.bulk_save_objects(rows)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def save_live_anomaly(
    session_id: str,
    parameter: str,
    value: float,
    threshold_min: float,
    threshold_max: float,
    severity: str,
    anomaly_type: str,
    description: str,
):
    """Record a single anomaly event for a live session."""
    db = SessionLocal()
    try:
        row = LiveAnomaly(
            session_id=session_id,
            parameter=parameter,
            value=value,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
            severity=severity,
            anomaly_type=anomaly_type,
            description=description,
        )
        db.add(row)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def close_live_session(
    session_id: str,
    total_records: int,
    anomaly_count: int,
    health_score: float,
    status: str = "COMPLETED",
):
    """Finalise a live session — set end time, totals, and status."""
    db = SessionLocal()
    try:
        row = (
            db.query(LiveSession)
            .filter(LiveSession.session_id == session_id)
            .first()
        )
        if row:
            row.end_time      = datetime.utcnow()
            row.total_records = total_records
            row.anomaly_count = anomaly_count
            row.health_score  = health_score
            row.status        = status
            db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def get_all_live_sessions():
    """Return all LiveSession rows ordered newest-first."""
    db = SessionLocal()
    try:
        return (
            db.query(LiveSession)
            .order_by(LiveSession.id.desc())
            .all()
        )
    finally:
        db.close()


def get_live_session_anomalies(session_id: str):
    """Return all anomalies for a given live session."""
    db = SessionLocal()
    try:
        return (
            db.query(LiveAnomaly)
            .filter(LiveAnomaly.session_id == session_id)
            .order_by(LiveAnomaly.id.desc())
            .all()
        )
    finally:
        db.close()
