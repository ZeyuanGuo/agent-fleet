"""Read-only GPU/cluster resource query client (HTTP primary + optional SSH loopback fallback)."""
from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
import yaml

from .registry import resolve_config_path

VALID_ACTIONS = {"summary", "recommend", "history"}
DEFAULT_USER_AGENT = "agent-fleet/1.0"
DEFAULT_TIMEOUT_SEC = 6.0


def load_resources_config(config_path: Optional[str | Path] = None) -> tuple[dict[str, Any], Path]:
    path = resolve_config_path(config_path)
    if not path.is_file():
        return {}, path
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = raw.get("resources_api")
    return (cfg if isinstance(cfg, dict) else {}), path


def _build_query(
    action: str,
    *,
    detail: str = "compact",
    host: Optional[str] = None,
    group: Optional[str] = None,
    min_vram_gb: Optional[float] = None,
    count: Optional[int] = None,
    prefer_group: Optional[str] = None,
    same_host: Optional[bool] = None,
    exclude_faulty: Optional[bool] = None,
    hours: Optional[int] = None,
) -> str:
    params: dict[str, str] = {}
    if action == "summary":
        if detail:
            params["detail"] = detail
        if host:
            params["host"] = host
        if group:
            params["group"] = group
    elif action == "recommend":
        if min_vram_gb is not None:
            params["min_vram_gb"] = str(min_vram_gb)
        if count is not None:
            params["count"] = str(count)
        if prefer_group:
            params["prefer_group"] = prefer_group
        if same_host is not None:
            params["same_host"] = "true" if same_host else "false"
        if exclude_faulty is not None:
            params["exclude_faulty"] = "true" if exclude_faulty else "false"
    elif action == "history":
        if host:
            params["host"] = host
        if group:
            params["group"] = group
        if hours is not None:
            params["hours"] = str(hours)
    qs = urllib.parse.urlencode(params)
    return f"{action}?{qs}" if qs else action


def _http_get_json(url: str, *, timeout_sec: float, user_agent: str) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object response from resources API")
    return parsed


def _ssh_fallback_get_json(
    ssh_host: str,
    local_url: str,
    *,
    timeout_sec: float,
    user_agent: str,
) -> dict[str, Any]:
    curl_timeout = max(2, int(round(timeout_sec)))
    remote_cmd = (
        f"curl -fsS --max-time {curl_timeout} "
        f"-H {shlex.quote('Accept: application/json')} "
        f"-H {shlex.quote(f'User-Agent: {user_agent}')} "
        f"{shlex.quote(local_url)}"
    )
    res = subprocess.run(
        [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            ssh_host,
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_sec + 6,
        check=False,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"ssh fallback exit {res.returncode}: {err[:300]}")
    parsed = json.loads(res.stdout)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object response from SSH fallback")
    return parsed


def fleet_gpu(
    action: str = "summary",
    *,
    detail: str = "compact",
    host: Optional[str] = None,
    group: Optional[str] = None,
    min_vram_gb: Optional[float] = None,
    count: Optional[int] = None,
    prefer_group: Optional[str] = None,
    same_host: Optional[bool] = None,
    exclude_faulty: Optional[bool] = None,
    hours: Optional[int] = None,
    config_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Query configured cluster GPU/resource monitor API (HTTP primary, optional SSH fallback)."""
    action = str(action or "summary").strip().lower()
    if action not in VALID_ACTIONS:
        return {
            "ok": False,
            "action": action,
            "error": f"Unsupported action '{action}'. Expected one of: {', '.join(sorted(VALID_ACTIONS))}",
        }

    cfg, reg_path = load_resources_config(config_path)
    base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
    fallback_ssh_host = str(cfg.get("fallback_ssh_host") or "").strip()
    fallback_local_url = str(cfg.get("fallback_local_url") or "").strip().rstrip("/")
    timeout_sec = float(cfg.get("timeout_sec", DEFAULT_TIMEOUT_SEC))
    user_agent = str(cfg.get("user_agent") or DEFAULT_USER_AGENT).strip()

    if not base_url and not (fallback_ssh_host and fallback_local_url):
        return {
            "ok": False,
            "action": action,
            "error": f"resources_api is not configured in {reg_path}",
        }

    suffix = _build_query(
        action,
        detail=detail,
        host=host,
        group=group,
        min_vram_gb=min_vram_gb,
        count=count,
        prefer_group=prefer_group,
        same_host=same_host,
        exclude_faulty=exclude_faulty,
        hours=hours,
    )

    http_err: Optional[str] = None
    if base_url:
        try:
            data = _http_get_json(f"{base_url}/{suffix}", timeout_sec=timeout_sec, user_agent=user_agent)
            return {"ok": True, "source": "http", "action": action, "data": data}
        except Exception as exc:
            http_err = f"{type(exc).__name__}: {exc}"

    if fallback_ssh_host and fallback_local_url:
        try:
            data = _ssh_fallback_get_json(
                fallback_ssh_host,
                f"{fallback_local_url}/{suffix}",
                timeout_sec=timeout_sec,
                user_agent=user_agent,
            )
            out: dict[str, Any] = {"ok": True, "source": "ssh_fallback", "action": action, "data": data}
            if http_err:
                out["http_error"] = http_err
            return out
        except Exception as exc:
            return {
                "ok": False,
                "action": action,
                "error": f"Primary HTTP failed ({http_err or 'unset'}); SSH fallback failed ({type(exc).__name__}: {exc})",
            }

    return {
        "ok": False,
        "action": action,
        "error": f"HTTP request failed ({http_err})",
    }
