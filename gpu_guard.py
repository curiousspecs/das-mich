"""Shared GPU preflight for Das Mich's LLM entry points (Slate D-2026-12-02-d, WR-964).

Call acquire() before the first model call; the hold is released at interpreter exit.
Refuses (SystemExit) when Grip/tools/gpu_preflight.py refuses or cannot run: unknown is
never "free". The hold is advisory; it only binds launchers that call this.

Fixture hook: GPU_PREFLIGHT_SCRIPT overrides the tool path (tests/test_gpu_guard.py).
"""
from __future__ import annotations

import atexit
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # Claude Projects
DEFAULT_TOOL = ROOT / "Grip" / "tools" / "gpu_preflight.py"
HOSTS = ("BORGCUBE", "VOYAGER")


def _tool() -> Path:
    return Path(os.environ.get("GPU_PREFLIGHT_SCRIPT") or DEFAULT_TOOL)


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(_tool()), *args], capture_output=True, text=True,
                          timeout=120, env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def acquire(job: str, gpu_gb: float = 8.0, host: str | None = None,
            ram_gb: float | None = None) -> str:
    """`host` is the machine the models load on (default: this one). `ram_gb` is the host
    memory the job needs there; None keeps the preflight's own default."""
    host = (host or socket.gethostname()).upper()
    if host not in HOSTS:
        sys.exit(f"REFUSED: GPU preflight does not know host {host!r}; unknown is never free.")
    args = ["acquire", "--host", host, "--organ", "studio", "--job", job, "--gpu-gb", str(gpu_gb)]
    if ram_gb is not None:
        args += ["--ram-gb", str(ram_gb)]
    try:
        r = _run(args)
    except Exception as exc:  # tool missing, timeout: refuse
        sys.exit(f"REFUSED: GPU preflight could not run ({exc}).")
    if r.returncode != 0:
        sys.exit("REFUSED by GPU preflight (do not start the job):\n" + (r.stdout or r.stderr))
    m = re.search(r"id=(\S+)", r.stdout)
    if not m:
        sys.exit("REFUSED: GPU preflight passed but printed no hold id.")
    ident = m.group(1)
    atexit.register(release, ident, host)
    return ident


def release(ident: str, host: str) -> None:
    try:
        _run(["release", "--host", host, "--id", ident, "--note", "DONE"])
    except Exception:
        pass
