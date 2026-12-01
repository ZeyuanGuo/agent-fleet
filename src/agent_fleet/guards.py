"""Safety guards: recursion depth, fail-closed sandbox egress verification, and path mapping."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import Optional

from .models import TargetSpec

SSH_BASE = [
    "ssh",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=2",
]


def check_recursion_depth(max_depth: int) -> int:
    """Enforce bounded cross-agent delegation depth."""
    cur = int(os.environ.get("AGENT_FLEET_DEPTH", "0") or "0")
    if cur >= max_depth:
        raise RuntimeError(
            f"AGENT_FLEET_DEPTH={cur} reached limit max_recursion_depth={max_depth}; "
            "refusing recursive cross-agent call."
        )
    return cur + 1


def get_self_target() -> Optional[str]:
    """Return the current agent's target identity, normalized for Linux host vs sbc container."""
    raw = (os.environ.get("AGENT_FLEET_SELF_TARGET") or "").strip()
    if not raw:
        return None
    if raw.startswith("auto."):
        suffix = raw.split(".", 1)[1]
        if sys.platform == "darwin":
            return f"mac.{suffix}"
        host = socket.gethostname().split(".")[0]
        env_part = "sbc" if Path("/.dockerenv").exists() else "host"
        return f"{host}.{env_part}.{suffix}"
    if sys.platform.startswith("linux"):
        in_docker = Path("/.dockerenv").exists()
        if in_docker and ".host." in raw:
            raw = raw.replace(".host.", ".sbc.", 1)
        elif not in_docker and ".sbc." in raw:
            raw = raw.replace(".sbc.", ".host.", 1)
    return raw


def get_visited() -> list[str]:
    """Return the non-empty target identities in the delegation history."""
    return [item.strip() for item in os.environ.get("AGENT_FLEET_VISITED", "").split(",") if item.strip()]


def check_no_self_or_cycle(target_name: str) -> list[str]:
    """Reject self-delegation and cycles, then extend the delegation history."""
    self_target = get_self_target()
    visited = get_visited()
    if self_target and target_name == self_target:
        raise RuntimeError(
            f"Self-delegation to {target_name!r} is refused; the task must be handled locally."
        )
    if target_name in visited:
        raise RuntimeError(f"Cyclic cross-agent delegation to {target_name!r} is refused.")
    return visited + ([self_target] if self_target and self_target not in visited else [])


def ssh_cmd(host: str, remote_cmd: str) -> list[str]:
    return SSH_BASE + [host, remote_cmd]


def verify_sbc_status(target: TargetSpec, timeout: int = 12) -> dict:
    """Fail-closed verification that sbc sandbox is running and pinned to required_egress."""
    if target.transport != "ssh+sbc":
        return {"checked": False, "reason": "not an sbc target"}

    assert target.ssh_host
    cmd = ssh_cmd(target.ssh_host, "sbc status")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{target.name}] sbc status failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:300]}"
        )
    try:
        info = json.loads(proc.stdout.strip())
    except Exception as exc:
        raise RuntimeError(f"[{target.name}] invalid JSON from sbc status: {exc}") from exc

    if not info.get("running"):
        raise RuntimeError(f"[{target.name}] sbc sandbox is NOT running (fail-closed).")
    if target.required_egress:
        if not info.get("exit_verified"):
            raise RuntimeError(f"[{target.name}] sbc egress is NOT verified (fail-closed).")
        actual = info.get("expected_exit")
        if actual != target.required_egress:
            raise RuntimeError(
                f"[{target.name}] sbc expected_exit={actual!r} != required_egress={target.required_egress!r} (fail-closed)."
            )
    return {
        "checked": True,
        "running": True,
        "exit_verified": info.get("exit_verified"),
        "expected_exit": info.get("expected_exit"),
    }


def map_paths(target: TargetSpec, cwd: Optional[str]) -> tuple[str, Optional[str], Optional[str]]:
    """Return (effective_cwd, host_cwd, sandbox_cwd).

    For ssh+sbc targets with sandbox_home_host configured:
      - If caller passes host path under sandbox_home_host, translate it cleanly to ~/... inside sbc.
      - If caller passes ~/foo or /home/<sandbox_user>/foo, compute matching host_cwd under sandbox_home_host.
    """
    raw = (cwd or target.default_cwd or "~").strip()
    if target.transport != "ssh+sbc":
        return raw, raw, None

    sb_home_host = (target.sandbox_home_host or "").rstrip("/")
    sb_user = target.sandbox_user or ""
    sb_abs_prefix = f"/home/{sb_user}" if sb_user else ""

    if sb_home_host and raw.startswith(sb_home_host):
        rel = raw[len(sb_home_host):].lstrip("/")
        sb_cwd = f"~/{rel}" if rel else "~"
        return sb_cwd, raw, sb_cwd

    if raw == "~" or raw.startswith("~/"):
        rel = raw[2:] if raw.startswith("~/") else ""
        host_cwd = f"{sb_home_host}/{rel}".rstrip("/") if sb_home_host else None
        return raw, host_cwd, raw

    if sb_abs_prefix and (raw == sb_abs_prefix or raw.startswith(sb_abs_prefix + "/")):
        rel = raw[len(sb_abs_prefix):].lstrip("/")
        host_cwd = f"{sb_home_host}/{rel}".rstrip("/") if sb_home_host else None
        return raw, host_cwd, raw

    return raw, None, raw


def resolve_transfer_remote_path(target: TargetSpec, remote_path: str) -> tuple[str, str]:
    """Translate a sandbox path to the real host path for rsync/scp on ssh+sbc targets.

    Returns (host_transfer_path, display_sandbox_path).
    """
    rp = remote_path.strip()
    if target.transport != "ssh+sbc" or not target.sandbox_home_host:
        return rp, rp

    sb_home_host = target.sandbox_home_host.rstrip("/")
    sb_user = target.sandbox_user or ""
    sb_abs_prefix = f"/home/{sb_user}" if sb_user else ""

    if rp.startswith(sb_home_host):
        rel = rp[len(sb_home_host):].lstrip("/")
        return rp, f"~/{rel}" if rel else "~"
    if rp == "~" or rp.startswith("~/"):
        rel = rp[2:] if rp.startswith("~/") else ""
        return (f"{sb_home_host}/{rel}".rstrip("/") if rel else sb_home_host), rp
    if sb_abs_prefix and (rp == sb_abs_prefix or rp.startswith(sb_abs_prefix + "/")):
        rel = rp[len(sb_abs_prefix):].lstrip("/")
        return (f"{sb_home_host}/{rel}".rstrip("/") if rel else sb_home_host), (f"~/{rel}" if rel else "~")
    return rp, rp
