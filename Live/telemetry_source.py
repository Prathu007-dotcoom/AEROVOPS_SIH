"""
telemetry_source.py
===================
Abstract TelemetrySource interface and concrete implementations.

The core analysis pipeline (AI, engineering checks, health score) calls
``get_latest()`` and receives the same normalized dict regardless of whether
the data came from an Excel file or a live MAVLink stream.
"""

from abc import ABC, abstractmethod
from typing import Optional
import time


class TelemetrySource(ABC):
    """
    Abstract base for all telemetry sources.

    Implementations must be safe to call from the Streamlit main thread.
    Any blocking I/O must happen in a background thread.
    """

    @abstractmethod
    def get_latest(self) -> Optional[dict]:
        """
        Return the most recent normalized telemetry record, or None if
        no data is currently available.

        The returned dict uses the project-standard field names defined in
        ``telemetry_normalizer.FIELDS``.  The fields used by the AI model
        are ``RPM``, ``CHT``, and ``Oil_Pressure``.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when live data is flowing."""

    @abstractmethod
    def status_label(self) -> str:
        """Human-readable connection / availability status string."""


# ---------------------------------------------------------------------------
# Excel source — thin wrapper so the pipeline treats Excel rows uniformly
# ---------------------------------------------------------------------------

class ExcelTelemetrySource(TelemetrySource):
    """
    Wraps a single DataFrame row (dict) produced by the existing Excel replay.
    The existing replay logic pushes rows here one by one; the pipeline calls
    get_latest() to consume them.

    This class intentionally contains minimal logic — the existing Excel
    simulation code in app.py already handles decryption and DataFrame parsing.
    This wrapper exists purely so the pipeline interface is consistent.
    """

    def __init__(self):
        self._latest: Optional[dict] = None
        self._available = False

    def push(self, record: dict):
        """Called by the Excel replay loop with each DataFrame row."""
        self._latest    = record
        self._available = True

    def clear(self):
        self._latest    = None
        self._available = False

    def get_latest(self) -> Optional[dict]:
        return self._latest

    def is_available(self) -> bool:
        return self._available

    def status_label(self) -> str:
        return "Excel Simulation" if self._available else "No file loaded"


# ---------------------------------------------------------------------------
# MAVLink live source
# ---------------------------------------------------------------------------

class MAVLinkTelemetrySource(TelemetrySource):
    """
    Live telemetry source backed by a MAVLinkReceiver background thread.

    Usage::

        src = MAVLinkTelemetrySource("udpin:0.0.0.0:14550")
        src.connect()
        # ... in Streamlit loop:
        rec = src.get_latest()
        src.disconnect()
    """

    def __init__(self, conn_string: str, baud: int = 57600):
        from Live.mavlink_receiver import MAVLinkReceiver
        from Live.telemetry_normalizer import normalize_mavlink

        self._receiver        = MAVLinkReceiver(conn_string, baud=baud)
        self._normalize       = normalize_mavlink
        self._conn_string     = conn_string
        self._last_record     = None
        self._last_record_ts  = 0.0

    def connect(self):
        self._receiver.connect()

    def disconnect(self):
        self._receiver.stop()
        self._last_record = None

    def get_latest(self) -> Optional[dict]:
        from Live.mavlink_receiver import STATUS_CONNECTED
        if self._receiver.status != STATUS_CONNECTED:
            return None
        msg_store = self._receiver.get_message_store()
        if not msg_store:
            return None
        rec = self._normalize(msg_store)
        self._last_record = rec
        return rec

    def is_available(self) -> bool:
        from Live.mavlink_receiver import STATUS_CONNECTED
        return self._receiver.status == STATUS_CONNECTED

    def status_label(self) -> str:
        return self._receiver.status

    # ── Extra MAVLink-specific properties (used by the Live UI) ────────────

    @property
    def raw_status(self) -> str:
        return self._receiver.status

    @property
    def sys_id(self):
        return self._receiver.sys_id

    @property
    def comp_id(self):
        return self._receiver.comp_id

    @property
    def mavlink_version(self):
        return self._receiver.mavlink_version

    @property
    def packet_rate(self) -> float:
        return self._receiver.packet_rate

    @property
    def last_heartbeat_ago(self) -> Optional[float]:
        return self._receiver.last_heartbeat_ago

    @property
    def error_message(self) -> str:
        return self._receiver.error_message
