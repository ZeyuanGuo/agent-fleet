"""MCP stdio server exposing agent-fleet tools (compatible with mcp 1.x FastMCP and 2.x MCPServer)."""
from __future__ import annotations

from typing import Optional

SERVER_INSTRUCTIONS = (
    "Orchestrate local and remote AI coding harnesses. Prefer routing eligible tasks to a "
    "harness whose quota reset is close (e.g., 2-3 days left) when its remaining quota ratio "
    "is clearly higher than its remaining time ratio, and modestly raise parallelism to avoid "
    "wasting expiring quota."
)

try:
    from mcp.server.mcpserver import MCPServer
    mcp = MCPServer("agent-fleet", instructions=SERVER_INSTRUCTIONS)
except ImportError:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("agent-fleet", instructions=SERVER_INSTRUCTIONS)

from . import resources, runner


@mcp.tool()
def fleet_list(machine: Optional[str] = None, harness: Optional[str] = None) -> dict:
    """List endpoints, account labels, egress constraints, and the current agent's self_target and visited targets."""
    return runner.list_targets(machine=machine, harness=harness)


@mcp.tool()
def fleet_status(target: Optional[str] = None, include_usage: bool = True) -> dict:
    """Check live reachability, sandbox .87 egress compliance, auth login state, and usage totals (also use this to spot harnesses near quota reset with ample remaining capacity)."""
    return runner.fleet_status(target=target, include_usage=include_usage)


@mcp.tool()
def fleet_run(
    target: str,
    prompt: str,
    cwd: Optional[str] = None,
    session_id: Optional[str] = None,
    title: Optional[str] = None,
    caller: Optional[str] = None,
    mode: str = "async",
    wait_sec: int = 0,
    use_tmux: bool = False,
    raw_prompt: bool = False,
    model: Optional[str] = None,
    effort: Optional[str] = None,
) -> dict:
    """Delegate a task (or resume native session_id) on a configured target harness.

    - Use wait_sec (e.g. 20-45) to collect quick tasks in one call; longer tasks return run_id & resume_cmd.
    - Set use_tmux=True on remote servers to keep an attachable live tmux pane.
    - Respects each host's native tool configuration; enforces fail-closed sandbox egress checks on ssh+sbc.
    - When a suitable harness is near quota reset (e.g. 2-3 days left) with high remaining quota relative to time left, prefer routing eligible tasks there and raising parallelism appropriately.
    """
    return runner.fleet_run(
        target=target,
        prompt=prompt,
        cwd=cwd,
        session_id=session_id,
        title=title,
        caller=caller,
        mode=mode,
        wait_sec=wait_sec,
        use_tmux=use_tmux,
        raw_prompt=raw_prompt,
        model=model,
        effort=effort,
    )


@mcp.tool()
def fleet_output(
    run_id: str,
    view: str = "summary",
    cursor: int = 0,
    max_chars: int = 8000,
    wait_sec: int = 0,
) -> dict:
    """Read output from a fleet run cleanly.

    Views:
      - 'summary': status, timing, path mapping, recent 6 events, final_text preview
      - 'final': clean final answer + session_id + usage (best for agent handoff)
      - 'delta': incremental bytes/events starting from `cursor` (returns `next_cursor`)
      - 'tail': ANSI-stripped tail of stdout/stderr logs
      - 'events': recent structured JSON events
      - 'raw': absolute paths to stdout.log, stderr.log, meta.json
    Pass wait_sec > 0 to block quietly until completion or new output arrives.
    """
    return runner.fleet_output(
        run_id=run_id,
        view=view,
        cursor=cursor,
        max_chars=max_chars,
        wait_sec=wait_sec,
    )


@mcp.tool()
def fleet_runs(
    status: Optional[str] = None,
    target: Optional[str] = None,
    origin: str = "agent_call",
    limit: int = 20,
) -> dict:
    """List runs: origin='agent_call' (MCP/CLI delegations), 'human' (native local sessions), or 'all'."""
    return runner.fleet_runs(status=status, target=target, origin=origin, limit=limit)


@mcp.tool()
def fleet_stop(run_id: str) -> dict:
    """Stop a running local, remote, or tmux-backed agent-fleet task."""
    return runner.fleet_stop(run_id=run_id)


@mcp.tool()
def fleet_transfer(
    target: str,
    direction: str,
    local_path: str,
    remote_path: str,
) -> dict:
    """Push or pull files/directories to a target, auto-mapping ssh+sbc sandbox paths to host storage."""
    return runner.fleet_transfer(
        target=target,
        direction=direction,
        local_path=local_path,
        remote_path=remote_path,
    )


@mcp.tool()
def fleet_gpu(
    action: str = "summary",
    detail: str = "compact",
    host: Optional[str] = None,
    group: Optional[str] = None,
    min_vram_gb: Optional[float] = None,
    count: Optional[int] = None,
    prefer_group: Optional[str] = None,
    same_host: Optional[bool] = None,
    exclude_faulty: Optional[bool] = None,
    hours: Optional[int] = None,
) -> dict:
    """Query live cluster GPU availability, placement recommendations, and usage history via the configured resources_api.

    Actions:
      - 'summary': group & per-host GPU rollup (detail='compact' by default, or 'full' for per-GPU rows; filter with host/group)
      - 'recommend': ranked candidate GPUs (min_vram_gb, count, prefer_group, same_host, exclude_faulty)
      - 'history': recent usage breakdown by user (hours, host, group)
    """
    return resources.fleet_gpu(
        action=action,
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


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
