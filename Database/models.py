from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.sql import func

from .database import Base


# ═══════════════════════════════════════════════════════════════════════════
#  EXISTING MODELS — DO NOT MODIFY
# ═══════════════════════════════════════════════════════════════════════════

class TelemetryFile(Base):
    """Stores metadata about each encrypted telemetry file that is uploaded."""

    __tablename__ = "telemetry_files"

    id = Column(Integer, primary_key=True, index=True)

    original_filename = Column(String, nullable=False)
    encrypted_filename = Column(String, nullable=False)
    file_size          = Column(Integer)
    encryption_method  = Column(String, default="Fernet")
    status             = Column(String, default="Encrypted")

    uploaded_at = Column(DateTime, server_default=func.now())


class FlightResult(Base):
    """Stores the completed analysis result for one telemetry session."""

    __tablename__ = "flight_results"

    id = Column(Integer, primary_key=True, index=True)

    telemetry_file_id = Column(
        Integer,
        ForeignKey("telemetry_files.id"),
        nullable=False
    )

    total_records = Column(Integer)
    max_rpm       = Column(Float)
    max_cht       = Column(Float)
    min_oil       = Column(Float)
    max_oil       = Column(Float)
    anomaly_count = Column(Integer)
    health_score  = Column(Float)

    auxiliary_metrics = Column(
        String,
        nullable=True
    )

    analyzed_at = Column(DateTime, server_default=func.now())


# ═══════════════════════════════════════════════════════════════════════════
#  NEW MODELS — Live MAVLink telemetry
# ═══════════════════════════════════════════════════════════════════════════

class LiveSession(Base):
    """
    One live MAVLink telemetry session (analogous to TelemetryFile for Excel).
    Created when the user clicks CONNECT; closed on DISCONNECT or app exit.
    """

    __tablename__ = "live_sessions"

    id            = Column(Integer, primary_key=True, index=True)
    session_id    = Column(String,  nullable=False, unique=True, index=True)  # e.g. "LIVE-20260908-143000"
    source        = Column(String,  default="MAVLink")
    conn_type     = Column(String)   # UDP / TCP / Serial
    conn_address  = Column(String)   # e.g. "udpin:0.0.0.0:14550"
    sys_id        = Column(Integer)
    comp_id       = Column(Integer)
    mavlink_ver   = Column(Integer)

    start_time    = Column(DateTime, server_default=func.now())
    end_time      = Column(DateTime, nullable=True)

    total_records = Column(Integer,  default=0)
    anomaly_count = Column(Integer,  default=0)
    health_score  = Column(Float,    nullable=True)
    status        = Column(String,   default="ACTIVE")  # ACTIVE / COMPLETED / LOST


class LiveTelemetryRecord(Base):
    """
    One normalized telemetry packet received during a live session.
    Only fields that the source actually provides are stored; unavailable
    fields are NULL (never fabricated).
    """

    __tablename__ = "live_telemetry_records"

    id         = Column(Integer, primary_key=True, index=True)
    session_id = Column(String,  ForeignKey("live_sessions.session_id"), nullable=False, index=True)
    recv_time  = Column(DateTime, server_default=func.now())

    # ── AI pipeline fields ─────────────────────────────────────────────────
    engine_rpm   = Column(Float,  nullable=True)   # maps to RPM
    cht          = Column(Float,  nullable=True)   # maps to CHT
    oil_pressure = Column(Float,  nullable=True)   # maps to Oil_Pressure

    # ── Flight data ────────────────────────────────────────────────────────
    altitude_m     = Column(Float,  nullable=True)
    airspeed_ms    = Column(Float,  nullable=True)
    groundspeed_ms = Column(Float,  nullable=True)
    heading_deg    = Column(Float,  nullable=True)
    lat            = Column(Float,  nullable=True)
    lon            = Column(Float,  nullable=True)

    # ── Power / control ────────────────────────────────────────────────────
    battery_voltage = Column(Float,  nullable=True)
    battery_current = Column(Float,  nullable=True)
    battery_pct     = Column(Float,  nullable=True)
    throttle_pct    = Column(Float,  nullable=True)
    flight_mode     = Column(String, nullable=True)

    # ── Vibration ──────────────────────────────────────────────────────────
    vibe_x = Column(Float, nullable=True)
    vibe_y = Column(Float, nullable=True)
    vibe_z = Column(Float, nullable=True)

    # ── Analysis result ────────────────────────────────────────────────────
    health_score     = Column(Float,   nullable=True)
    anomaly_detected = Column(Boolean, default=False)


class LiveAnomaly(Base):
    """
    An anomaly event detected (by AI or engineering checks) during a live session.
    """

    __tablename__ = "live_anomalies"

    id         = Column(Integer, primary_key=True, index=True)
    session_id = Column(String,  ForeignKey("live_sessions.session_id"), nullable=False, index=True)
    detected_at = Column(DateTime, server_default=func.now())

    parameter     = Column(String, nullable=True)  # e.g. "CHT", "RPM"
    value         = Column(Float,  nullable=True)
    threshold_min = Column(Float,  nullable=True)
    threshold_max = Column(Float,  nullable=True)
    severity      = Column(String, nullable=True)  # CRITICAL / WARNING / AI_ANOMALY
    anomaly_type  = Column(String, nullable=True)  # ENGINEERING / AI
    description   = Column(String, nullable=True)
