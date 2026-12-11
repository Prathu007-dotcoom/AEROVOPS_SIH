"""
telemetry_normalizer.py
=======================
Converts raw MAVLink message fields into the project-standard normalized
telemetry dict that the existing AI pipeline expects.

Internal field names match the existing DataFrame columns used by the AI:
    RPM          ← engine_rpm
    CHT          ← cylinder_head_temp / egt / engine_temp  (best available)
    Oil_Pressure ← oil_pressure

All other fields are carried as extras for the Live dashboard but are NOT
required by the AI model.  Any field that is unavailable from the source
is set to None — never invented.
"""

from typing import Optional
import math


# ---------------------------------------------------------------------------
# Standard field names (internal project schema)
# ---------------------------------------------------------------------------
FIELDS = [
    "timestamp",
    "RPM",           # engine_rpm  → used by AI model
    "CHT",           # cylinder/engine temp °C → used by AI model
    "Oil_Pressure",  # bar → used by AI model
    # ── extras ──
    "altitude_m",
    "airspeed_ms",
    "groundspeed_ms",
    "heading_deg",
    "lat",
    "lon",
    "battery_voltage",
    "battery_current",
    "battery_pct",
    "throttle_pct",
    "flight_mode",
    "vibe_x",
    "vibe_y",
    "vibe_z",
    "sys_id",
    "comp_id",
    "mavlink_version",
]


def _safe(value, default=None):
    """Return value if it is finite and not absurdly large; else default."""
    try:
        if value is None:
            return default
        f = float(value)
        if not math.isfinite(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def empty_record() -> dict:
    """Return a normalized record with all fields set to None."""
    return {k: None for k in FIELDS}


def normalize_mavlink(msg_store: dict) -> dict:
    """
    Build a normalized telemetry record from the latest MAVLink message cache.

    ``msg_store`` is a dict keyed by MAVLink message type name, e.g.::

        {
          "HEARTBEAT": <MAVLink heartbeat msg>,
          "VFR_HUD":   <MAVLink VFR_HUD msg>,
          ...
        }

    Returns a dict whose keys match ``FIELDS``.
    Missing fields are ``None``.
    """
    rec = empty_record()

    import time
    rec["timestamp"] = time.time()

    # ── HEARTBEAT ──────────────────────────────────────────────────────────
    hb = msg_store.get("HEARTBEAT")
    if hb is not None:
        rec["sys_id"]          = getattr(hb, "_header", None) and getattr(hb._header, "srcSystem", None)
        rec["comp_id"]         = getattr(hb, "_header", None) and getattr(hb._header, "srcComponent", None)
        rec["mavlink_version"] = getattr(hb, "mavlink_version", None)
        # flight_mode: translate base_mode / custom_mode to a string label
        try:
            rec["flight_mode"] = str(hb.custom_mode)
        except Exception:
            pass

    # ── VFR_HUD ────────────────────────────────────────────────────────────
    hud = msg_store.get("VFR_HUD")
    if hud is not None:
        rec["airspeed_ms"]    = _safe(getattr(hud, "airspeed",   None))
        rec["groundspeed_ms"] = _safe(getattr(hud, "groundspeed", None))
        rec["heading_deg"]    = _safe(getattr(hud, "heading",     None))
        rec["altitude_m"]     = _safe(getattr(hud, "alt",         None))
        rec["throttle_pct"]   = _safe(getattr(hud, "throttle",    None))

    # ── GLOBAL_POSITION_INT ────────────────────────────────────────────────
    gp = msg_store.get("GLOBAL_POSITION_INT")
    if gp is not None:
        lat = _safe(getattr(gp, "lat", None))
        lon = _safe(getattr(gp, "lon", None))
        if lat is not None:
            rec["lat"] = lat / 1e7
        if lon is not None:
            rec["lon"] = lon / 1e7
        if rec["altitude_m"] is None:
            rec["altitude_m"] = _safe(getattr(gp, "relative_alt", None))
            if rec["altitude_m"] is not None:
                rec["altitude_m"] /= 1000.0   # mm → m

    # ── SYS_STATUS / BATTERY_STATUS ────────────────────────────────────────
    ss = msg_store.get("SYS_STATUS")
    if ss is not None:
        v = _safe(getattr(ss, "voltage_battery", None))
        if v is not None and v > 0:
            rec["battery_voltage"] = v / 1000.0   # mV → V
        c = _safe(getattr(ss, "current_battery", None))
        if c is not None and c >= 0:
            rec["battery_current"] = c / 100.0    # cA → A
        pct = _safe(getattr(ss, "battery_remaining", None))
        if pct is not None and pct >= 0:
            rec["battery_pct"] = pct

    bat = msg_store.get("BATTERY_STATUS")
    if bat is not None and rec["battery_voltage"] is None:
        volts = getattr(bat, "voltages", [])
        if volts and len(volts) > 0 and volts[0] != 65535:
            rec["battery_voltage"] = volts[0] / 1000.0
        pct = _safe(getattr(bat, "battery_remaining", None))
        if pct is not None and pct >= 0 and rec["battery_pct"] is None:
            rec["battery_pct"] = pct

    # ── ENGINE_STATUS (ArduPilot) ──────────────────────────────────────────
    eng = msg_store.get("EFI_STATUS")
    if eng is not None:
        rec["RPM"]          = _safe(getattr(eng, "rpm",              None))
        rec["CHT"]          = _safe(getattr(eng, "cylinder_head_temperature", None))
        rec["Oil_Pressure"] = _safe(getattr(eng, "oil_pressure",     None))

    # ── RAW_RPM (some autopilots) ──────────────────────────────────────────
    raw_rpm = msg_store.get("RPM")
    if raw_rpm is not None and rec["RPM"] is None:
        rec["RPM"] = _safe(getattr(raw_rpm, "rpm1", None))

    # ── VIBRATION ──────────────────────────────────────────────────────────
    vib = msg_store.get("VIBRATION")
    if vib is not None:
        rec["vibe_x"] = _safe(getattr(vib, "vibration_x", None))
        rec["vibe_y"] = _safe(getattr(vib, "vibration_y", None))
        rec["vibe_z"] = _safe(getattr(vib, "vibration_z", None))

    # ── SCALED_PRESSURE / RAW_IMU fallback for CHT ─────────────────────────
    # Some setups report EGT via NAMED_VALUE_FLOAT
    nvf = msg_store.get("NAMED_VALUE_FLOAT")
    if nvf is not None and rec["CHT"] is None:
        name = str(getattr(nvf, "name", "")).strip().upper()
        if name in ("CHT", "EGT", "ENGTEMP", "CYLTEMP"):
            rec["CHT"] = _safe(getattr(nvf, "value", None))
        if name in ("RPM", "ENGRPM") and rec["RPM"] is None:
            rec["RPM"] = _safe(getattr(nvf, "value", None))
        if name in ("OILPRES", "OILPRESS") and rec["Oil_Pressure"] is None:
            rec["Oil_Pressure"] = _safe(getattr(nvf, "value", None))

    return rec


def available_fields(rec: dict) -> list:
    """Return list of field names that are not None in this record."""
    return [k for k, v in rec.items() if v is not None]


def fields_for_ai(rec: dict) -> Optional[dict]:
    """
    Return a dict with only RPM, CHT, Oil_Pressure if all three are available.
    Returns None if any required field is missing (AI cannot run).
    """
    rpm = rec.get("RPM")
    cht = rec.get("CHT")
    oil = rec.get("Oil_Pressure")
    if rpm is None or cht is None or oil is None:
        return None
    return {"RPM": rpm, "CHT": cht, "Oil_Pressure": oil}
