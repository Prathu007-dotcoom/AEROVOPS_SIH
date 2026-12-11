"""
mavlink_receiver.py
===================
Background-thread MAVLink telemetry receiver.

Responsibilities
----------------
* Open a UDP / TCP / Serial connection via pymavlink.
* Wait for a valid HEARTBEAT before reporting CONNECTED.
* Continuously decode incoming MAVLink messages into a shared message store.
* Expose connection status and the latest normalized packet.
* Clean shutdown via stop().

Thread safety
-------------
All shared state is protected by a threading.Lock.
The Streamlit main thread only reads; this thread only writes.

Status lifecycle
----------------
DISCONNECTED → CONNECTING → CONNECTED
                                └─► CONNECTION_LOST  (heartbeat timeout)
DISCONNECTED → CONNECTING → NO_TELEMETRY_FOUND  (timeout, no heartbeat)
DISCONNECTED → CONNECTING → CONNECTION_ERROR     (bad address / OS error)
"""

import threading
import time
import logging
from typing import Optional

log = logging.getLogger(__name__)

# Connection status constants
STATUS_DISCONNECTED      = "DISCONNECTED"
STATUS_CONNECTING        = "CONNECTING"
STATUS_CONNECTED         = "CONNECTED"
STATUS_NO_TELEMETRY      = "NO_TELEMETRY_FOUND"
STATUS_CONNECTION_ERROR  = "CONNECTION_ERROR"
STATUS_CONNECTION_LOST   = "CONNECTION_LOST"

# How long to wait for the first heartbeat before giving up (seconds)
HEARTBEAT_TIMEOUT = 10.0

# How long without a heartbeat before declaring CONNECTION_LOST (seconds)
HEARTBEAT_LOST_TIMEOUT = 5.0


class MAVLinkReceiver:
    """
    Thread-safe MAVLink telemetry receiver.

    Parameters
    ----------
    conn_string : str
        pymavlink connection string, e.g.
            "udpin:0.0.0.0:14550"
            "tcp:127.0.0.1:5760"
            "COM3"              (serial, baud via baud param)
    baud : int
        Baud rate — only used for serial connections.
    """

    def __init__(self, conn_string: str, baud: int = 57600):
        self._conn_string = conn_string
        self._baud        = baud

        self._lock        = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event  = threading.Event()

        # Shared state (guarded by _lock)
        self._status           = STATUS_DISCONNECTED
        self._msg_store: dict  = {}          # latest msg per type
        self._last_hb_time: float = 0.0
        self._packet_count     = 0
        self._packet_rate      = 0.0
        self._sys_id           = None
        self._comp_id          = None
        self._mavlink_version  = None
        self._error_message    = ""

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def error_message(self) -> str:
        with self._lock:
            return self._error_message

    @property
    def sys_id(self):
        with self._lock:
            return self._sys_id

    @property
    def comp_id(self):
        with self._lock:
            return self._comp_id

    @property
    def mavlink_version(self):
        with self._lock:
            return self._mavlink_version

    @property
    def packet_rate(self) -> float:
        with self._lock:
            return round(self._packet_rate, 1)

    @property
    def last_heartbeat_ago(self) -> Optional[float]:
        with self._lock:
            if self._last_hb_time == 0:
                return None
            return round(time.time() - self._last_hb_time, 1)

    def get_message_store(self) -> dict:
        """Return a shallow copy of the latest message store."""
        with self._lock:
            return dict(self._msg_store)

    def connect(self):
        """Start the background receiver thread."""
        if self._thread and self._thread.is_alive():
            return   # already running

        self._stop_event.clear()
        with self._lock:
            self._status          = STATUS_CONNECTING
            self._msg_store       = {}
            self._last_hb_time    = 0.0
            self._packet_count    = 0
            self._packet_rate     = 0.0
            self._sys_id          = None
            self._comp_id         = None
            self._mavlink_version = None
            self._error_message   = ""

        self._thread = threading.Thread(
            target=self._run,
            name="MAVLinkReceiver",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        """Signal the background thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._lock:
            self._status = STATUS_DISCONNECTED

    # ── Background thread ──────────────────────────────────────────────────

    def _run(self):
        try:
            from pymavlink import mavutil
        except ImportError:
            with self._lock:
                self._status        = STATUS_CONNECTION_ERROR
                self._error_message = "pymavlink is not installed."
            return

        conn = None
        try:
            # Build connection
            cs = self._conn_string
            if cs.startswith("COM") or cs.startswith("/dev/"):
                conn = mavutil.mavlink_connection(cs, baud=self._baud)
            else:
                conn = mavutil.mavlink_connection(cs)

            # Wait for first heartbeat
            log.info("MAVLink: waiting for heartbeat on %s", cs)
            start = time.time()
            while not self._stop_event.is_set():
                msg = conn.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
                if msg:
                    with self._lock:
                        self._status          = STATUS_CONNECTED
                        self._last_hb_time    = time.time()
                        self._sys_id          = msg.get_srcSystem()
                        self._comp_id         = msg.get_srcComponent()
                        self._mavlink_version = getattr(msg, "mavlink_version", None)
                        self._msg_store["HEARTBEAT"] = msg
                    log.info("MAVLink: heartbeat received. SysID=%s", self._sys_id)
                    break
                if time.time() - start > HEARTBEAT_TIMEOUT:
                    with self._lock:
                        self._status        = STATUS_NO_TELEMETRY
                        self._error_message = "No heartbeat received within timeout."
                    return

            if self._stop_event.is_set():
                return

            # Main receive loop
            rate_window_start = time.time()
            rate_window_count = 0

            while not self._stop_event.is_set():
                msg = conn.recv_match(blocking=True, timeout=1.0)
                if msg is None:
                    # Check heartbeat timeout
                    with self._lock:
                        elapsed = time.time() - self._last_hb_time
                        if elapsed > HEARTBEAT_LOST_TIMEOUT and self._status == STATUS_CONNECTED:
                            self._status = STATUS_CONNECTION_LOST
                            log.warning("MAVLink: heartbeat lost (%.1fs)", elapsed)
                    continue

                msg_type = msg.get_type()
                if msg_type == "BAD_DATA":
                    continue

                now = time.time()
                with self._lock:
                    self._msg_store[msg_type] = msg
                    self._packet_count += 1
                    rate_window_count  += 1

                    if msg_type == "HEARTBEAT":
                        self._last_hb_time    = now
                        self._sys_id          = msg.get_srcSystem()
                        self._comp_id         = msg.get_srcComponent()
                        self._mavlink_version = getattr(msg, "mavlink_version", None)
                        if self._status == STATUS_CONNECTION_LOST:
                            self._status = STATUS_CONNECTED
                            log.info("MAVLink: connection restored.")

                # Update packet rate every second
                elapsed_window = now - rate_window_start
                if elapsed_window >= 1.0:
                    with self._lock:
                        self._packet_rate = rate_window_count / elapsed_window
                    rate_window_count  = 0
                    rate_window_start  = now

        except Exception as exc:
            log.error("MAVLink receiver error: %s", exc, exc_info=True)
            with self._lock:
                self._status        = STATUS_CONNECTION_ERROR
                self._error_message = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
