# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Ensure a local Jaeger is up before pushing traces — check, then auto-start.

When the OTLP endpoint is local and unreachable, this brings Jaeger up on its
own instead of just printing a hint:

    1. is the OTLP port already reachable (and a jaeger container running)? → done
    2. is the Docker daemon running?  no → start Docker Desktop (macOS) and wait
    3. is the jaeger container running? no → `docker run` all-in-one and wait
    4. poll the OTLP port until it accepts connections

Every step degrades gracefully: anything it cannot do (no Docker on Linux, port
conflict, image pull timeout) is reported as a status + hint, never an
exception — the caller falls back to writing OTLP/JSON to disk.

Pure standard library (socket + subprocess).
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

_JAEGER_IMAGE = "jaegertracing/all-in-one:latest"
_JAEGER_NAME = "jaeger"
_UI_PORT = 16686

_RUN_CMD = [
    "docker", "run", "--rm", "-d", "--name", _JAEGER_NAME,
    "-p", "127.0.0.1:16686:16686", "-p", "127.0.0.1:4318:4318", _JAEGER_IMAGE,
]

MANUAL_HINT = (
    "Start Jaeger manually:\n"
    "  docker run --rm -d --name jaeger -p 127.0.0.1:16686:16686 -p 127.0.0.1:4318:4318 "
    f"{_JAEGER_IMAGE}"
)


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    """Run a command, capturing output, never raising."""
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        return subprocess.CompletedProcess(cmd, 1, "", f"{type(e).__name__}: {e}")


def _host_port(endpoint: str) -> tuple[str, int]:
    u = urlparse(endpoint)
    host = u.hostname or "localhost"
    port = u.port or (443 if u.scheme == "https" else 80)
    return host, port


def _is_local(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def tcp_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def docker_cli_present() -> bool:
    return _run(["docker", "--version"], timeout=10).returncode == 0


def docker_daemon_up() -> bool:
    return _run(["docker", "info"], timeout=15).returncode == 0


def jaeger_container_running() -> bool:
    r = _run(["docker", "ps", "--filter", f"name=^/{_JAEGER_NAME}$",
              "--filter", "status=running", "--format", "{{.Names}}"], timeout=15)
    return r.returncode == 0 and _JAEGER_NAME in r.stdout.splitlines()


# --------------------------------------------------------------------------- #
# Start steps
# --------------------------------------------------------------------------- #
def start_docker_daemon(wait: float = 90) -> bool:
    """Start the Docker daemon and wait until it answers. macOS only (Docker Desktop)."""
    if sys.platform == "darwin":
        _run(["open", "-a", "Docker"], timeout=20)
    else:
        # Linux/other: starting the daemon needs privileges we won't assume.
        return False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if docker_daemon_up():
            return True
        time.sleep(3)
    return docker_daemon_up()


def start_jaeger_container(timeout: float = 360) -> tuple[bool, str]:
    """`docker run` the all-in-one image (pulls on first use). Returns (ok, msg)."""
    # Clear any stale (stopped) container holding the name.
    _run(["docker", "rm", "-f", _JAEGER_NAME], timeout=20)
    r = _run(_RUN_CMD, timeout=timeout)
    if r.returncode == 0:
        return True, (r.stdout.strip()[:12] or "started")
    err = (r.stderr or r.stdout).strip()
    if "port is already allocated" in err or "address already in use" in err:
        return False, "port 4318/16686 already in use by another process"
    return False, err[:200] or "docker run failed"


def wait_port(host: str, port: int, wait: float = 60) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if tcp_open(host, port):
            return True
        time.sleep(2)
    return tcp_open(host, port)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def ensure_jaeger(endpoint: str, auto_start: bool = True) -> dict:
    """Make sure Jaeger is reachable at ``endpoint``, starting it if needed.

    Returns a dict: ``{status, started, steps[], hint?, ui}`` where ``status`` is
    one of: ``reachable``, ``started``, ``unreachable`` (auto_start off),
    ``remote_unreachable``, ``no_docker_cli``, ``no_docker_daemon``,
    ``port_conflict``, ``container_failed``, ``timeout``.
    """
    host, port = _host_port(endpoint)
    ui = f"http://{'localhost' if _is_local(host) else host}:{_UI_PORT}"
    steps: list[str] = []
    local = _is_local(host)

    # 1. Already up?
    if local:
        if jaeger_container_running() and tcp_open(host, port):
            return {"status": "reachable", "started": False, "steps": steps, "ui": ui}
    elif tcp_open(host, port):
        return {"status": "reachable", "started": False, "steps": steps, "ui": ui}

    if not auto_start:
        return {"status": "unreachable", "started": False, "steps": steps,
                "hint": MANUAL_HINT, "ui": ui}

    if not local:
        # We won't manage a remote collector.
        return {"status": "remote_unreachable", "started": False, "steps": steps,
                "hint": f"OTLP endpoint {endpoint} is remote and unreachable.",
                "ui": ui}

    # A non-jaeger process squatting on the OTLP port — don't fight it.
    if tcp_open(host, port) and not jaeger_container_running():
        return {"status": "port_conflict", "started": False, "steps": steps,
                "hint": (f"Port {port} is in use but no jaeger container is "
                         "running. Free it or point --endpoint elsewhere."),
                "ui": ui}

    # 2. Docker CLI + daemon.
    if not docker_cli_present():
        return {"status": "no_docker_cli", "started": False, "steps": steps,
                "hint": "Docker is not installed. " + MANUAL_HINT, "ui": ui}
    if not docker_daemon_up():
        steps.append("Docker daemon not running — starting Docker…")
        if not start_docker_daemon():
            return {"status": "no_docker_daemon", "started": False, "steps": steps,
                    "hint": ("Could not start the Docker daemon automatically. "
                             "Start Docker, then re-run. " + MANUAL_HINT), "ui": ui}
        steps.append("Docker daemon ready")

    # 3. Jaeger container.
    if not jaeger_container_running():
        steps.append("Starting Jaeger container (pulls image on first run)…")
        ok, msg = start_jaeger_container()
        if not ok:
            status = "port_conflict" if "in use" in msg else "container_failed"
            return {"status": status, "started": False, "steps": steps,
                    "hint": msg + ". " + MANUAL_HINT, "ui": ui}
        steps.append(f"Jaeger container started ({msg})")

    # 4. Wait for the OTLP receiver.
    if wait_port(host, port, wait=60):
        steps.append("Jaeger OTLP receiver ready")
        return {"status": "started", "started": True, "steps": steps, "ui": ui}
    return {"status": "timeout", "started": False, "steps": steps,
            "hint": "Jaeger started but the OTLP port did not come up in time. "
                    "Re-run to push.", "ui": ui}
