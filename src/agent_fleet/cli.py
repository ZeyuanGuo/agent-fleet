"""Unified CLI matching agent-fleet MCP tools (usable by dsh, shells, and scripts)."""
from __future__ import annotations

import argparse
import json
import sys

from . import resources, runner


def _print(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-fleet", description="Unified AI harness orchestrator CLI")
    parser.add_argument("--config", help="Override registry.yaml path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List configured endpoints")
    p_list.add_argument("--machine")
    p_list.add_argument("--harness")

    p_status = sub.add_parser("status", help="Check live reachability, egress, auth, and usage")
    p_status.add_argument("target", nargs="?")
    p_status.add_argument("--no-usage", action="store_true")

    p_run = sub.add_parser("run", help="Run a prompt on a target harness")
    p_run.add_argument("target")
    p_run.add_argument("prompt")
    p_run.add_argument("--cwd")
    p_run.add_argument("--session-id")
    p_run.add_argument("--title")
    p_run.add_argument("--caller")
    p_run.add_argument("--mode", default="async", choices=["async", "sync"])
    p_run.add_argument("--wait-sec", type=int, default=0)
    p_run.add_argument("--tmux", action="store_true")
    p_run.add_argument("--raw-prompt", action="store_true")
    p_run.add_argument("--model")
    p_run.add_argument("--effort")

    p_out = sub.add_parser("output", help="Inspect output of a run")
    p_out.add_argument("run_id")
    p_out.add_argument("--view", default="summary", choices=["summary", "final", "delta", "tail", "events", "raw"])
    p_out.add_argument("--cursor", type=int, default=0)
    p_out.add_argument("--max-chars", type=int, default=8000)
    p_out.add_argument("--wait-sec", type=int, default=0)

    p_runs = sub.add_parser("runs", help="List agent calls and/or human sessions")
    p_runs.add_argument("--status")
    p_runs.add_argument("--target")
    p_runs.add_argument("--origin", default="agent_call", choices=["agent_call", "human", "all"])
    p_runs.add_argument("--limit", type=int, default=20)

    p_stop = sub.add_parser("stop", help="Stop a running task")
    p_stop.add_argument("run_id")

    p_tr = sub.add_parser("transfer", help="Push or pull files with sandbox path mapping")
    p_tr.add_argument("target")
    p_tr.add_argument("direction", choices=["push", "pull"])
    p_tr.add_argument("local_path")
    p_tr.add_argument("remote_path")

    p_gpu = sub.add_parser("gpu", help="Query cluster GPU availability, recommendations, and history")
    p_gpu.add_argument("action", nargs="?", default="summary", choices=["summary", "recommend", "history"])
    p_gpu.add_argument("--detail", default="compact", choices=["compact", "full"])
    p_gpu.add_argument("--host")
    p_gpu.add_argument("--group")
    p_gpu.add_argument("--min-vram-gb", type=float)
    p_gpu.add_argument("--count", type=int)
    p_gpu.add_argument("--prefer-group")
    p_gpu.add_argument("--same-host", action=argparse.BooleanOptionalAction, default=None)
    p_gpu.add_argument("--exclude-faulty", action=argparse.BooleanOptionalAction, default=None)
    p_gpu.add_argument("--hours", type=int)

    args = parser.parse_args(argv)
    if args.cmd == "list":
        _print(runner.list_targets(machine=args.machine, harness=args.harness, config_path=args.config))
    elif args.cmd == "status":
        _print(runner.fleet_status(target=args.target, include_usage=not args.no_usage, config_path=args.config))
    elif args.cmd == "run":
        _print(runner.fleet_run(
            target=args.target, prompt=args.prompt, cwd=args.cwd, session_id=args.session_id,
            title=args.title, caller=args.caller, mode=args.mode, wait_sec=args.wait_sec,
            use_tmux=args.tmux, raw_prompt=args.raw_prompt, model=args.model, effort=args.effort,
            config_path=args.config,
        ))
    elif args.cmd == "output":
        _print(runner.fleet_output(
            run_id=args.run_id, view=args.view, cursor=args.cursor,
            max_chars=args.max_chars, wait_sec=args.wait_sec, config_path=args.config,
        ))
    elif args.cmd == "runs":
        _print(runner.fleet_runs(
            status=args.status, target=args.target, origin=args.origin,
            limit=args.limit, config_path=args.config,
        ))
    elif args.cmd == "stop":
        _print(runner.fleet_stop(args.run_id, config_path=args.config))
    elif args.cmd == "transfer":
        _print(runner.fleet_transfer(args.target, args.direction, args.local_path, args.remote_path, config_path=args.config))
    elif args.cmd == "gpu":
        _print(resources.fleet_gpu(
            action=args.action,
            detail=args.detail,
            host=args.host,
            group=args.group,
            min_vram_gb=args.min_vram_gb,
            count=args.count,
            prefer_group=args.prefer_group,
            same_host=args.same_host,
            exclude_faulty=args.exclude_faulty,
            hours=args.hours,
            config_path=args.config,
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
