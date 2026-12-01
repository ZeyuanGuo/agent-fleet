"""Load and validate the target registry YAML."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional
import yaml

from .models import TargetSpec

VALID_HARNESSES = {"claude", "codex", "dsh", "agy"}
VALID_TRANSPORTS = {"local", "ssh", "ssh+sbc"}


def resolve_config_path(explicit: Optional[str | Path] = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_path = os.environ.get("AGENT_FLEET_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    candidates = [
        Path.home() / ".config/agent-fleet/registry.yaml",
        Path.home() / "agent-hub/mcp/agent-fleet/registry.yaml",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def load_registry(config_path: Optional[str | Path] = None) -> tuple[int, dict[str, TargetSpec], Path]:
    path = resolve_config_path(config_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Registry config not found at {path}. "
            "Set AGENT_FLEET_CONFIG or create ~/.config/agent-fleet/registry.yaml."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    max_depth = int(raw.get("max_recursion_depth", 2))
    raw_targets = raw.get("targets") or {}
    targets: dict[str, TargetSpec] = {}
    for name, cfg in raw_targets.items():
        harness = str(cfg.get("harness", "")).strip()
        transport = str(cfg.get("transport", "")).strip()
        binary = str(cfg.get("binary", harness)).strip()
        ssh_host = cfg.get("ssh_host")
        local_os = str(cfg.get("local_os", "")).strip().lower()
        remote_ssh_host = str(cfg.get("remote_ssh_host", "")).strip()
        if transport == "local" and local_os and remote_ssh_host:
            is_local = (local_os == "darwin" and sys.platform == "darwin") or (
                local_os == "linux" and sys.platform.startswith("linux")
            )
            if not is_local:
                transport = "ssh"
                ssh_host = remote_ssh_host
        if harness not in VALID_HARNESSES:
            raise ValueError(f"Target '{name}': unsupported harness '{harness}'")
        if transport not in VALID_TRANSPORTS:
            raise ValueError(f"Target '{name}': unsupported transport '{transport}'")
        if transport in {"ssh", "ssh+sbc"} and not ssh_host:
            raise ValueError(f"Target '{name}': ssh_host is required for transport '{transport}'")
        required_egress = cfg.get("required_egress")
        sandbox_user = cfg.get("sandbox_user")
        sandbox_home_host = cfg.get("sandbox_home_host")
        targets[name] = TargetSpec(
            name=name,
            harness=harness,
            transport=transport,
            binary=binary,
            ssh_host=str(ssh_host).strip() if ssh_host is not None else None,
            account_label=str(cfg.get("account_label", "default")),
            required_egress=str(required_egress).strip() if required_egress is not None else None,
            sandbox_user=str(sandbox_user).strip() if sandbox_user is not None else None,
            sandbox_home_host=str(sandbox_home_host).strip() if sandbox_home_host is not None else None,
            default_cwd=str(cfg.get("default_cwd", "~")),
            extra_env={str(k): str(v) for k, v in (cfg.get("extra_env") or {}).items()},
            notes=str(cfg.get("notes", "")),
        )
    return max_depth, targets, path
