import os
import socket
import struct
from pathlib import Path
from typing import Optional
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

# ── Load .env from project root (one level above this file's folder) ──────────
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_env_path, override=True)
except ImportError:
    pass  # dotenv not installed; fall back to system environment variables

# ── Connection string ──────────────────────────────────────────────────────────
# Set DATABASE_URL in .env / environment variables or Streamlit Cloud Secrets —
# never hard-code credentials here.
def _get_database_url() -> str:
    """Resolve DATABASE_URL from environment variables or Streamlit Secrets."""
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return url

    try:
        import streamlit as st

        if "DATABASE_URL" in st.secrets:
            secret_url = str(st.secrets["DATABASE_URL"]).strip()
            if secret_url:
                return secret_url
    except (ImportError, FileNotFoundError, KeyError):
        pass
    except Exception as exc:
        raise EnvironmentError(
            "Failed to read DATABASE_URL from Streamlit Secrets. "
            "Ensure your Secrets TOML quotes the value, e.g.:\n"
            '  DATABASE_URL = "postgresql://user:password@host/dbname?sslmode=require"'
        ) from exc

    raise EnvironmentError(
        "DATABASE_URL is not set.\n"
        "Set it in one of the following places:\n"
        "  1. Environment variable or .env file in the project root:\n"
        "       DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require\n"
        "  2. Streamlit Community Cloud Secrets (TOML):\n"
        '       DATABASE_URL = "postgresql://user:password@host/dbname?sslmode=require"'
    )


DATABASE_URL = _get_database_url()


def _query_public_dns_a(hostname: str, dns_server: str, timeout: float = 2.5) -> Optional[str]:
    """Query an IPv4 A record via RFC 1035 UDP DNS when the local resolver refuses lookup."""
    tx_id = int.from_bytes(os.urandom(2), "big")
    header = struct.pack("!HHHHHH", tx_id, 0x0100, 1, 0, 0, 0)
    qname = b"".join(bytes([len(p)]) + p.encode("ascii") for p in hostname.strip(".").split(".")) + b"\x00"
    query = header + qname + struct.pack("!HH", 1, 1)

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        sock.sendto(query, (dns_server, 53))
        resp, _ = sock.recvfrom(4096)

    if len(resp) < 12 or struct.unpack("!H", resp[:2])[0] != tx_id:
        return None

    qdcount, ancount = struct.unpack("!HH", resp[4:8])
    offset = 12
    for _ in range(qdcount):
        while offset < len(resp) and resp[offset] != 0:
            if (resp[offset] & 0xC0) == 0xC0:
                offset += 2
                break
            offset += 1 + resp[offset]
        else:
            offset += 1
        offset += 4

    for _ in range(ancount):
        if offset >= len(resp):
            break
        if (resp[offset] & 0xC0) == 0xC0:
            offset += 2
        else:
            while offset < len(resp) and resp[offset] != 0:
                offset += 1 + resp[offset]
            offset += 1
        if offset + 10 > len(resp):
            break
        rtype, _, _, rdlength = struct.unpack("!HHIH", resp[offset:offset + 10])
        offset += 10
        if rtype == 1 and rdlength == 4 and offset + 4 <= len(resp):
            return socket.inet_ntoa(resp[offset:offset + 4])
        offset += rdlength
    return None


def _resolve_hostaddr_fallback(hostname: str, port: int = 5432) -> Optional[str]:
    """Return a fallback IPv4 hostaddr only when OS DNS resolution fails."""
    try:
        socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        return None
    except socket.gaierror:
        for dns_server in ("8.8.8.8", "1.1.1.1"):
            try:
                ip = _query_public_dns_a(hostname, dns_server)
                if ip:
                    return ip
            except OSError:
                continue
        return None


# ── Engine ─────────────────────────────────────────────────────────────────────
# pool_pre_ping  — validates connections before use (important for Neon serverless)
# pool_recycle   — refreshes connections every 5 min to avoid stale sockets
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
)


@event.listens_for(engine, "do_connect")
def _apply_dns_fallback(dialect, conn_rec, cargs, cparams):
    """Preserve TLS SNI host while supplying hostaddr if local DNS refuses Neon hostnames."""
    host = cparams.get("host")
    if host and "hostaddr" not in cparams:
        port = int(cparams.get("port") or 5432)
        fallback_ip = _resolve_hostaddr_fallback(host, port)
        if fallback_ip:
            cparams["hostaddr"] = fallback_ip

# ── Session factory ────────────────────────────────────────────────────────────
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# ── ORM base class ─────────────────────────────────────────────────────────────
Base = declarative_base()
