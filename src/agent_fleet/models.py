"""Core dataclasses for agent-fleet."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class TargetSpec:
    """Configuration for one machine + harness execution endpoint."""

    name: str
    harness: str  # claude | codex | dsh | agy
    transport: str  # local | ssh | ssh+sbc
    binary: str
    ssh_host: Optional[str] = None
    account_label: str = "default"
    required_egress: Optional[str] = None
    sandbox_user: Optional[str] = None
    sandbox_home_host: Optional[str] = None
    default_cwd: str = "~"
    extra_env: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunRecord:
    """Persistent execution metadata for one delegated run."""

    run_id: str
    target: str
    harness: str
    transport: str
    origin: str  # "agent_call" | "human"
    caller: str
    title: str
    status: str  # "running" | "completed" | "failed" | "stopped"
    started_at: str
    finished_at: Optional[str] = None
    pid: Optional[int] = None
    remote_pid: Optional[int] = None
    tmux_session: Optional[str] = None
    native_session_id: Optional[str] = None
    cwd: str = "~"
    host_cwd: Optional[str] = None
    sandbox_cwd: Optional[str] = None
    resume_cmd: Optional[str] = None
    tmux_attach_cmd: Optional[str] = None
    run_dir: str = ""
    exit_code: Optional[int] = None
    usage: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
