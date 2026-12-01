"""Core execution engine for agent-fleet MCP and CLI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any, Optional

from .guards import (
    SSH_BASE,
    check_no_self_or_cycle,
    check_recursion_depth,
    get_self_target,
    get_visited,
    map_paths,
    resolve_transfer_remote_path,
    ssh_cmd,
    verify_sbc_status,
)
from .harnesses import (
    build_harness_argv,
    build_remote_shell_command,
    build_resume_cmd,
    parse_harness_output,
    wrap_agent_prompt,
)
from .models import RunRecord, TargetSpec
from .registry import load_registry

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def state_root() -> Path:
    custom = os.environ.get("AGENT_FLEET_STATE_DIR")
    root = Path(custom).expanduser() if custom else (Path.home() / ".local/state/agent-fleet")
    root.mkdir(parents=True, exist_ok=True)
    return root


def runs_root() -> Path:
    p = state_root() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_meta(run_dir: Path, rec: RunRecord) -> None:
    tmp = run_dir / ".meta.json.tmp"
    tmp.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, run_dir / "meta.json")


def _read_meta(run_dir: Path) -> Optional[RunRecord]:
    p = run_dir / "meta.json"
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return RunRecord(**data)


def _append_usage_log(rec: RunRecord) -> None:
    line = json.dumps({
        "at": rec.finished_at or rec.started_at,
        "run_id": rec.run_id,
        "target": rec.target,
        "harness": rec.harness,
        "origin": rec.origin,
        "caller": rec.caller,
        "status": rec.status,
        "native_session_id": rec.native_session_id,
        "usage": rec.usage,
    }, ensure_ascii=False)
    with (state_root() / "usage.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _refresh_record(rec: RunRecord, targets: dict[str, TargetSpec]) -> RunRecord:
    run_dir = Path(rec.run_dir)
    rc_file = run_dir / "exit_code"
    if rec.status == "running" and (rc_file.is_file() or not _pid_alive(rec.pid)):
        if rc_file.is_file():
            try:
                rec.exit_code = int(rc_file.read_text().strip())
            except ValueError:
                rec.exit_code = 1
        else:
            rec.exit_code = 0
        rec.status = "completed" if rec.exit_code == 0 else "failed"
        rec.finished_at = rec.finished_at or now_iso()
        stdout_txt = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace") if (run_dir / "stdout.log").exists() else ""
        parsed = parse_harness_output(rec.harness, stdout_txt)
        if parsed["session_id"]:
            rec.native_session_id = parsed["session_id"]
        if parsed["usage"]:
            rec.usage = parsed["usage"]
        tgt = targets.get(rec.target)
        if tgt and rec.native_session_id:
            rec.resume_cmd = build_resume_cmd(tgt, rec.native_session_id)
        _write_meta(run_dir, rec)
        _append_usage_log(rec)
    else:
        # Even while running, extract native_session_id if already emitted
        stdout_p = run_dir / "stdout.log"
        if rec.status == "running" and not rec.native_session_id and stdout_p.exists():
            parsed = parse_harness_output(rec.harness, stdout_p.read_text(encoding="utf-8", errors="replace"))
            if parsed["session_id"]:
                rec.native_session_id = parsed["session_id"]
                tgt = targets.get(rec.target)
                if tgt:
                    rec.resume_cmd = build_resume_cmd(tgt, rec.native_session_id)
                _write_meta(run_dir, rec)
    return rec


def list_targets(machine: Optional[str] = None, harness: Optional[str] = None, config_path: Optional[str] = None) -> dict[str, Any]:
    max_depth, targets, cfg_path = load_registry(config_path)
    items = []
    for t in targets.values():
        if machine and not t.name.startswith(machine) and t.ssh_host != machine:
            continue
        if harness and t.harness != harness:
            continue
        items.append(t.to_dict())
    return {
        "config_path": str(cfg_path),
        "max_recursion_depth": max_depth,
        "self_target": get_self_target(),
        "visited": get_visited(),
        "count": len(items),
        "targets": items,
    }


def _local_os_mismatch(target: TargetSpec) -> Optional[str]:
    if target.transport != "local":
        return None
    if sys.platform != "darwin" and (
        target.name.startswith("mac.") or target.binary.startswith(("/Users/", "/Applications/"))
    ):
        return "macOS-local endpoint (only directly callable when running on Mac)"
    if sys.platform == "darwin" and target.binary.startswith("/home/"):
        return "Linux-local endpoint (only directly callable on that Linux host)"
    return None


def _probe_auth(target: TargetSpec) -> dict[str, Any]:
    h = target.harness
    try:
        if target.transport == "local":
            mismatch = _local_os_mismatch(target)
            if mismatch:
                return {"reachable": False, "auth": mismatch}
            if h == "codex":
                p = subprocess.run([target.binary, "login", "status"], capture_output=True, text=True, timeout=8)
                return {"reachable": True, "auth": (p.stdout or p.stderr).strip().splitlines()[-1]}
            if h == "dsh":
                exists = Path(target.binary).exists() or shutil.which(target.binary) is not None
                return {"reachable": exists, "auth": "local-profile" if exists else "binary-missing"}
            if h == "agy":
                exists = shutil.which(target.binary) is not None or Path(target.binary).exists()
                return {"reachable": exists, "auth": "local-app" if exists else "binary-missing"}
        elif target.transport == "ssh":
            assert target.ssh_host
            cmd_str = "export PATH=$HOME/.local/bin:/opt/homebrew/bin:$HOME/.nvm/versions/node/v22.18.0/bin:$PATH; "
            if h == "codex":
                cmd_str += f"{shlex.quote(target.binary)} login status 2>&1 | tail -n1"
            elif h == "agy":
                cmd_str += (
                    f"bin=$(command -v {shlex.quote(target.binary)} 2>/dev/null) && "
                    f"([ -s \"$HOME/.gemini/antigravity-cli/antigravity-oauth-token\" ] "
                    f"&& echo \"$bin (oauth-ok)\" || "
                    f"([ \"$(uname -s)\" = \"Darwin\" ] && echo \"$bin (macos-keychain)\" || echo \"$bin (login-needed)\"))"
                )
            elif h == "dsh":
                cmd_str += f"[ -x {shlex.quote(target.binary)} ] && echo \"local-profile\" || which {shlex.quote(target.binary)}"
            else:
                cmd_str += f"which {shlex.quote(target.binary)}"
            p = subprocess.run(ssh_cmd(target.ssh_host, f"bash -lc {shlex.quote(cmd_str)}"), capture_output=True, text=True, timeout=12)
            return {"reachable": p.returncode == 0, "auth": (p.stdout or p.stderr).strip()[:160]}
        elif target.transport == "ssh+sbc":
            eg = verify_sbc_status(target, timeout=10)
            assert target.ssh_host
            if h == "claude":
                probe = "claude auth status 2>&1 | grep -iE 'loggedIn|authMethod|email|orgName' | tr '\\n' ' '"
            elif h == "codex":
                probe = "PATH=$HOME/.nvm/versions/node/v22.18.0/bin:$PATH codex login status 2>&1 | tail -n1"
            elif h == "agy":
                probe = (
                    f"PATH=$HOME/.local/bin:$PATH; "
                    f"bin=$(command -v {shlex.quote(target.binary)} 2>/dev/null) && "
                    f"([ -s \"$HOME/.gemini/antigravity-cli/antigravity-oauth-token\" ] "
                    f"&& echo \"$bin (oauth-ok)\" || echo \"$bin (login-needed)\")"
                )
            else:
                probe = f"which {shlex.quote(target.binary)}"
            p = subprocess.run(ssh_cmd(target.ssh_host, f"sbc exec -- bash -lc {shlex.quote(probe)}"), capture_output=True, text=True, timeout=15)
            return {"reachable": p.returncode == 0, "egress": eg, "auth": (p.stdout or p.stderr).strip()[:200]}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}
    return {"reachable": False}


def fleet_status(target: Optional[str] = None, include_usage: bool = True, config_path: Optional[str] = None) -> dict[str, Any]:
    _, targets, _ = load_registry(config_path)
    selected = [targets[target]] if target else list(targets.values())
    probe_results: dict[str, dict[str, Any]] = {}
    if len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(selected))) as pool:
            futs = {t.name: pool.submit(_probe_auth, t) for t in selected}
            for t in selected:
                probe_results[t.name] = futs[t.name].result()
    elif selected:
        probe_results[selected[0].name] = _probe_auth(selected[0])

    probes = {}
    for t in selected:
        probes[t.name] = {
            "harness": t.harness,
            "transport": t.transport,
            "account_label": t.account_label,
            **probe_results[t.name],
        }

    usage_summary: dict[str, Any] = {}
    if include_usage:
        ul = state_root() / "usage.jsonl"
        by_target: dict[str, dict[str, Any]] = {}
        if ul.is_file():
            for ln in ul.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                tname = row.get("target", "unknown")
                agg = by_target.setdefault(tname, {"calls": 0, "completed": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0})
                agg["calls"] += 1
                if row.get("status") == "completed":
                    agg["completed"] += 1
                elif row.get("status") == "failed":
                    agg["failed"] += 1
                u = row.get("usage") or {}
                agg["input_tokens"] += int(u.get("input_tokens") or 0)
                agg["output_tokens"] += int(u.get("output_tokens") or 0)
        usage_summary = by_target

    return {"checked_at": now_iso(), "targets": probes, "usage_summary": usage_summary}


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
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    max_depth, targets, _ = load_registry(config_path)
    if target not in targets:
        raise KeyError(f"Unknown target '{target}'. Available: {', '.join(targets.keys())}")
    spec = targets[target]
    mismatch = _local_os_mismatch(spec)
    if mismatch:
        raise RuntimeError(f"Target '{target}' is not reachable from this host: {mismatch}")
    next_depth = check_recursion_depth(max_depth)
    next_visited = check_no_self_or_cycle(spec.name)

    # Infrastructure fail-closed guard for sandboxed targets
    if spec.transport == "ssh+sbc":
        verify_sbc_status(spec)

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    caller_name = caller or os.environ.get("AGENT_FLEET_CALLER") or "agent"
    eff_cwd, host_cwd, sandbox_cwd = map_paths(spec, cwd)
    final_prompt = wrap_agent_prompt(prompt, caller_name, run_id, raw_prompt=raw_prompt)
    argv, local_cwd = build_harness_argv(spec, final_prompt, eff_cwd, session_id=session_id, model=model, effort=effort)

    run_dir = runs_root() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(final_prompt, encoding="utf-8")

    tmux_name: Optional[str] = None
    tmux_attach: Optional[str] = None
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"

    # Build wrapper script so exit_code is reliably written atomically when process completes
    if spec.transport == "local":
        work_dir = os.path.expanduser(local_cwd or "~")
        env_overrides = dict(os.environ)
        env_overrides["AGENT_FLEET_DEPTH"] = str(next_depth)
        for k, v in spec.extra_env.items():
            env_overrides[k] = v
        env_overrides["AGENT_FLEET_SELF_TARGET"] = spec.name
        env_overrides["AGENT_FLEET_VISITED"] = ",".join(next_visited)

        if use_tmux and shutil.which("tmux"):
            tmux_name = f"af-{caller_name}-{run_id[-6:]}"
            tmux_attach = f"tmux attach -t {tmux_name}"
            inner = f"cd {shlex.quote(work_dir)} && {' '.join(shlex.quote(a) for a in argv)}; echo $? > {shlex.quote(str(run_dir / 'exit_code'))}"
            cmd_line = (
                f"tmux new-session -d -s {shlex.quote(tmux_name)} bash -lc {shlex.quote(inner)} && "
                f"tmux pipe-pane -o -t {shlex.quote(tmux_name)} {shlex.quote('cat >> ' + str(stdout_path))}"
            )
            proc = subprocess.Popen(["bash", "-lc", cmd_line], env=env_overrides, start_new_session=True)
        else:
            launcher = (
                f"{' '.join(shlex.quote(a) for a in argv)} < /dev/null "
                f"> {shlex.quote(str(stdout_path))} 2> {shlex.quote(str(stderr_path))}; "
                f"echo $? > {shlex.quote(str(run_dir / 'exit_code'))}"
            )
            proc = subprocess.Popen(["bash", "-lc", launcher], cwd=work_dir, env=env_overrides, start_new_session=True)
    else:
        assert spec.ssh_host
        remote_cmd = build_remote_shell_command(spec, argv, eff_cwd, next_depth, next_visited=next_visited)
        if use_tmux:
            tmux_name = f"af-{caller_name}-{run_id[-6:]}"
            tmux_attach = f"ssh {spec.ssh_host} -t 'tmux attach -t {tmux_name}'"
            r_script = (
                f"tmux new-session -d -s {shlex.quote(tmux_name)} {shlex.quote(remote_cmd)} && "
                f"echo RUNNING_IN_TMUX={tmux_name}"
            )
            # Also follow remote output locally by running ssh directly when non-tmux is preferred;
            # with tmux, stream tmux pipe to local stdout.log via SSH tailer:
            remote_wrapped = (
                f"tmux new-session -d -s {shlex.quote(tmux_name)} {shlex.quote(remote_cmd + '; echo __AF_EXIT__:$?')}; "
                f"while tmux has-session -t {shlex.quote(tmux_name)} 2>/dev/null; do sleep 1; done"
            )
            # Better: mirror pane logs continuously when use_tmux=True
            remote_wrapped = (
                f"rlog=/tmp/af_{run_id}.log; rm -f \"$rlog\"; "
                f"tmux new-session -d -s {shlex.quote(tmux_name)} bash -lc "
                + shlex.quote(f"({remote_cmd}) > \"$rlog\" 2>&1; echo $? > /tmp/af_{run_id}.rc")
                + f"; tail -F \"$rlog\" 2>/dev/null & tpid=$!; "
                + f"while tmux has-session -t {shlex.quote(tmux_name)} 2>/dev/null; do sleep 1; done; "
                + f"sleep 0.3; kill $tpid 2>/dev/null || true; "
                + f"rc=$(cat /tmp/af_{run_id}.rc 2>/dev/null || echo 0); rm -f \"$rlog\" /tmp/af_{run_id}.rc; exit $rc"
            )
            full_ssh = ssh_cmd(spec.ssh_host, remote_wrapped)
        else:
            full_ssh = ssh_cmd(spec.ssh_host, remote_cmd)

        launcher = (
            f"{' '.join(shlex.quote(a) for a in full_ssh)} < /dev/null "
            f"> {shlex.quote(str(stdout_path))} 2> {shlex.quote(str(stderr_path))}; "
            f"echo $? > {shlex.quote(str(run_dir / 'exit_code'))}"
        )
        proc = subprocess.Popen(["bash", "-lc", launcher], start_new_session=True)

    rec = RunRecord(
        run_id=run_id,
        target=spec.name,
        harness=spec.harness,
        transport=spec.transport,
        origin="agent_call",
        caller=caller_name,
        title=title or f"[{caller_name}] {prompt[:60].replace(chr(10), ' ')}",
        status="running",
        started_at=now_iso(),
        pid=proc.pid,
        tmux_session=tmux_name,
        cwd=eff_cwd,
        host_cwd=host_cwd,
        sandbox_cwd=sandbox_cwd,
        tmux_attach_cmd=tmux_attach,
        run_dir=str(run_dir),
    )
    _write_meta(run_dir, rec)

    wait_target = wait_sec if mode != "sync" else max(wait_sec, 120)
    if wait_target > 0:
        deadline = time.time() + wait_target
        while time.time() < deadline:
            proc.poll()
            rec = _refresh_record(rec, targets)
            if rec.status != "running":
                break
            time.sleep(0.5)

    rec = _refresh_record(rec, targets)
    res = rec.to_dict()
    if rec.status != "running":
        out = fleet_output(run_id, view="final", config_path=config_path)
        res["final_text"] = out.get("final_text", "")
    return res


def fleet_output(
    run_id: str,
    view: str = "summary",
    cursor: int = 0,
    max_chars: int = 8000,
    wait_sec: int = 0,
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    _, targets, _ = load_registry(config_path)
    run_dir = runs_root() / run_id
    rec = _read_meta(run_dir)
    if not rec:
        raise FileNotFoundError(f"Unknown run_id: {run_id}")

    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"

    if wait_sec > 0:
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            rec = _refresh_record(rec, targets)
            if rec.status != "running":
                break
            if view == "delta" and stdout_path.exists() and stdout_path.stat().st_size > cursor:
                break
            time.sleep(0.5)

    rec = _refresh_record(rec, targets)
    raw_bytes = stdout_path.read_bytes() if stdout_path.exists() else b""
    total_bytes = len(raw_bytes)
    stdout_txt = raw_bytes.decode("utf-8", errors="replace")
    stderr_txt = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
    parsed = parse_harness_output(rec.harness, stdout_txt)

    base = {
        "run_id": rec.run_id,
        "target": rec.target,
        "harness": rec.harness,
        "origin": rec.origin,
        "caller": rec.caller,
        "status": rec.status,
        "exit_code": rec.exit_code,
        "native_session_id": rec.native_session_id or parsed["session_id"],
        "resume_cmd": rec.resume_cmd,
        "tmux_attach_cmd": rec.tmux_attach_cmd,
        "usage": rec.usage or parsed["usage"],
        "total_bytes": total_bytes,
    }

    if view == "final":
        txt = parsed["final_text"]
        if len(txt) > max_chars:
            txt = txt[-max_chars:]
        return {**base, "final_text": txt, "stderr_tail": stderr_txt[-1000:] if rec.status == "failed" else ""}

    if view == "delta":
        safe_cur = max(0, min(cursor, total_bytes))
        chunk = raw_bytes[safe_cur: safe_cur + max_chars * 2].decode("utf-8", errors="replace")
        next_cur = min(total_bytes, safe_cur + len(chunk.encode("utf-8")))
        delta_parsed = parse_harness_output(rec.harness, chunk)
        return {
            **base,
            "cursor": safe_cur,
            "next_cursor": next_cur,
            "has_more": next_cur < total_bytes,
            "delta_events": delta_parsed["events"],
            "delta_text": ANSI_RE.sub("", chunk)[:max_chars],
        }

    if view == "tail":
        cleaned = ANSI_RE.sub("", stdout_txt)
        return {**base, "tail": cleaned[-max_chars:], "stderr_tail": ANSI_RE.sub("", stderr_txt)[-2000:]}

    if view == "events":
        return {**base, "events": parsed["events"][-50:]}

    if view == "raw":
        return {**base, "stdout_path": str(stdout_path), "stderr_path": str(stderr_path), "meta_path": str(run_dir / "meta.json")}

    # default: summary
    final_preview = parsed["final_text"]
    if len(final_preview) > max_chars:
        final_preview = "...\n" + final_preview[-max_chars:]
    return {
        **base,
        "started_at": rec.started_at,
        "finished_at": rec.finished_at,
        "host_cwd": rec.host_cwd,
        "sandbox_cwd": rec.sandbox_cwd,
        "recent_events": parsed["events"][-6:],
        "final_text": final_preview,
        "stderr_tail": stderr_txt[-800:] if stderr_txt.strip() else "",
    }


def _scan_human_sessions(limit: int = 10) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # Local Codex sessions
    codex_dir = Path.home() / ".codex/sessions"
    if codex_dir.is_dir():
        for p in sorted(codex_dir.rglob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
            items.append({
                "origin": "human",
                "harness": "codex",
                "target": "mac.codex",
                "native_session_id": p.stem,
                "modified_at": dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
                "path": str(p),
            })
    # Local DeepSeek Harness sessions
    dsh_dir = Path.home() / ".dsh/sessions"
    if dsh_dir.is_dir():
        for p in sorted(dsh_dir.rglob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
            items.append({
                "origin": "human",
                "harness": "dsh",
                "target": "mac.dsh",
                "native_session_id": p.stem,
                "modified_at": dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
                "path": str(p),
            })
    # Local Antigravity CLI and desktop conversations
    seen_agy: set[str] = set()
    for agy_dir in (
        Path.home() / ".gemini/antigravity-cli/conversations",
        Path.home() / ".gemini/antigravity/conversations",
    ):
        if agy_dir.is_dir():
            for p in sorted(agy_dir.glob("*.pb"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
                if p.stem in seen_agy:
                    continue
                seen_agy.add(p.stem)
                items.append({
                    "origin": "human",
                    "harness": "agy",
                    "target": "mac.agy",
                    "native_session_id": p.stem,
                    "modified_at": dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
                    "path": str(p),
                })
    items.sort(key=lambda x: x["modified_at"], reverse=True)
    return items[:limit]


def fleet_runs(
    status: Optional[str] = None,
    target: Optional[str] = None,
    origin: str = "agent_call",
    limit: int = 20,
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    _, targets, _ = load_registry(config_path)
    agent_runs: list[dict[str, Any]] = []
    if origin in ("agent_call", "all"):
        dirs = sorted(runs_root().iterdir(), key=lambda p: p.name, reverse=True)
        for d in dirs:
            if not d.is_dir():
                continue
            rec = _read_meta(d)
            if not rec:
                continue
            rec = _refresh_record(rec, targets)
            if status and rec.status != status:
                continue
            if target and rec.target != target:
                continue
            agent_runs.append({
                "run_id": rec.run_id,
                "origin": rec.origin,
                "caller": rec.caller,
                "target": rec.target,
                "status": rec.status,
                "title": rec.title,
                "native_session_id": rec.native_session_id,
                "started_at": rec.started_at,
                "finished_at": rec.finished_at,
            })
            if len(agent_runs) >= limit:
                break

    human_runs = _scan_human_sessions(limit=limit) if origin in ("human", "all") else []
    if target and human_runs:
        human_runs = [h for h in human_runs if h["target"] == target]

    return {"agent_runs": agent_runs, "human_sessions": human_runs}


def fleet_stop(run_id: str, config_path: Optional[str] = None) -> dict[str, Any]:
    _, targets, _ = load_registry(config_path)
    run_dir = runs_root() / run_id
    rec = _read_meta(run_dir)
    if not rec:
        raise FileNotFoundError(f"Unknown run_id: {run_id}")
    if rec.tmux_session:
        tgt = targets.get(rec.target)
        if tgt and tgt.ssh_host:
            subprocess.run(ssh_cmd(tgt.ssh_host, f"tmux kill-session -t {shlex.quote(rec.tmux_session)}"), capture_output=True, timeout=10)
        else:
            subprocess.run(["tmux", "kill-session", "-t", rec.tmux_session], capture_output=True, timeout=10)
    if _pid_alive(rec.pid):
        try:
            os.killpg(rec.pid, 15)  # terminate process group cleanly
        except Exception:
            try:
                os.kill(rec.pid, 15)
            except Exception:
                pass
    rec.status = "stopped"
    rec.finished_at = now_iso()
    _write_meta(run_dir, rec)
    _append_usage_log(rec)
    return rec.to_dict()


def fleet_transfer(
    target: str,
    direction: str,
    local_path: str,
    remote_path: str,
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    """Push or pull files/directories cleanly, auto-translating sandbox <-> host paths."""
    _, targets, _ = load_registry(config_path)
    if target not in targets:
        raise KeyError(f"Unknown target '{target}'")
    if direction not in ("push", "pull"):
        raise ValueError("direction must be 'push' or 'pull'")
    spec = targets[target]
    local_expanded = str(Path(local_path).expanduser())

    if spec.transport == "local":
        remote_expanded = str(Path(remote_path).expanduser())
        src, dst = (local_expanded, remote_expanded) if direction == "push" else (remote_expanded, local_expanded)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        if Path(src).is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        return {"ok": True, "direction": direction, "local_path": local_expanded, "host_path": remote_expanded, "sandbox_path": None}

    assert spec.ssh_host
    host_path, sandbox_path = resolve_transfer_remote_path(spec, remote_path)
    if direction == "push":
        subprocess.run(ssh_cmd(spec.ssh_host, f"mkdir -p {shlex.quote(str(Path(host_path).parent))}"), check=True, timeout=15)
        src, dst = local_expanded, f"{spec.ssh_host}:{host_path}"
    else:
        Path(local_expanded).parent.mkdir(parents=True, exist_ok=True)
        src, dst = f"{spec.ssh_host}:{host_path}", local_expanded

    use_rsync = shutil.which("rsync") is not None
    cmd = ["rsync", "-az", src, dst] if use_rsync else ["scp", "-r", src, dst]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 and use_rsync:
        proc = subprocess.run(["scp", "-r", src, dst], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Transfer failed: {(proc.stderr or proc.stdout).strip()[:400]}")
    return {
        "ok": True,
        "direction": direction,
        "target": target,
        "local_path": local_expanded,
        "host_path": host_path,
        "sandbox_path": sandbox_path if spec.transport == "ssh+sbc" else None,
    }
