"""Harness-specific command builders and stream-json output parsers."""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Optional

from .models import TargetSpec


def wrap_agent_prompt(prompt: str, caller: str, run_id: str, raw_prompt: bool = False) -> str:
    """Add a 2-line machine delegation header unless raw_prompt=True."""
    if raw_prompt:
        return prompt
    header = (
        f"[Agent Delegation | caller={caller} | run_id={run_id}]\n"
        "请直接聚焦任务并给出明确结论与修改/产出文件路径，省去寒暄。\n\n"
    )
    return header + prompt


def _env_prefix(
    target: TargetSpec,
    next_depth: int,
    is_remote: bool = False,
    next_visited: Optional[list[str]] = None,
) -> str:
    pairs = [f"AGENT_FLEET_DEPTH={next_depth}"]
    for k, v in target.extra_env.items():
        pairs.append(f"{k}={shlex.quote(v)}")
    pairs.append(f"AGENT_FLEET_SELF_TARGET={shlex.quote(target.name)}")
    if next_visited:
        pairs.append(f"AGENT_FLEET_VISITED={shlex.quote(','.join(next_visited))}")
    if is_remote:
        # Ensure nvm/local/homebrew/sbc binaries are discoverable in non-interactive shells.
        path_pre = 'PATH="$HOME/.local/bin:/opt/homebrew/bin:$HOME/.nvm/versions/node/v22.18.0/bin:/opt/sbc/bin:$PATH"'
        return "export " + path_pre + " " + " ".join(pairs) + "; "
    return ""


def build_harness_argv(
    target: TargetSpec,
    prompt: str,
    effective_cwd: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    effort: Optional[str] = None,
) -> tuple[list[str], Optional[str]]:
    """Build native CLI argv and optional cwd to execute inside.

    Follows each host's native configuration without adding extra permission lockouts.
    """
    h = target.harness
    b = target.binary

    if h == "claude":
        argv = [b, "-p", "--output-format", "stream-json", "--verbose", "--dangerously-skip-permissions"]
        if session_id:
            argv.extend(["--resume", session_id])
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        argv.append(prompt)
        return argv, effective_cwd

    if h == "codex":
        if session_id:
            argv = [b, "exec", "resume", session_id, "--json", "--skip-git-repo-check"]
            if model:
                argv.extend(["-m", model])
            argv.append(prompt)
            return argv, effective_cwd
        argv = [b, "exec", "--json", "--skip-git-repo-check", "-C", effective_cwd]
        if model:
            argv.extend(["-m", model])
        if effort:
            argv.extend(["-c", f'model_reasoning_effort="{effort}"'])
        argv.append(prompt)
        return argv, effective_cwd

    if h == "dsh":
        argv = [b, "--profile", "headless", "--json"]
        if session_id:
            argv.extend(["--session-id", session_id])
        argv.append(prompt)
        return argv, effective_cwd

    if h == "agy":
        argv = [b, "--output-format", "stream-json", "--dangerously-skip-permissions", "--disable-slash-commands"]
        if session_id:
            argv.extend(["--conversation", session_id])
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        argv.extend(["--print", prompt])
        return argv, effective_cwd

    raise ValueError(f"Unsupported harness: {h}")


def build_remote_shell_command(
    target: TargetSpec,
    argv: list[str],
    effective_cwd: str,
    next_depth: int,
    next_visited: Optional[list[str]] = None,
) -> str:
    """Build remote bash -lc payload cleanly preserving cwd and sbc boundary."""
    cd_target = "~" if effective_cwd == "~" else (
        "$HOME/" + shlex.quote(effective_cwd[2:]) if effective_cwd.startswith("~/") else shlex.quote(effective_cwd)
    )
    quoted_argv = " ".join(shlex.quote(a) for a in argv)
    env_prefix = _env_prefix(target, next_depth, is_remote=True, next_visited=next_visited)
    inner = f"{env_prefix}cd {cd_target} && exec {quoted_argv} < /dev/null"
    if target.transport == "ssh+sbc":
        return f"sbc exec -- bash -lc {shlex.quote(inner)}"
    return f"bash -lc {shlex.quote(inner)}"


def build_resume_cmd(target: TargetSpec, session_id: Optional[str]) -> Optional[str]:
    if not session_id:
        return None
    h = target.harness
    if h == "claude":
        base = f"claude --resume {session_id}"
    elif h == "codex":
        base = f"codex resume {session_id}"
    elif h == "dsh":
        base = f"dsh tui --resume {session_id}"
    elif h == "agy":
        base = f"agy --conversation {session_id}"
    else:
        return None

    if target.transport == "ssh+sbc" and target.ssh_host:
        return f"ssh {target.ssh_host} -t 'sbc exec -- {base}'"
    if target.transport == "ssh" and target.ssh_host:
        return f"ssh {target.ssh_host} -t '{base}'"
    return base


def _extract_claude_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                chunks.append(blk.get("text", ""))
        return "".join(chunks)
    return ""


def parse_harness_output(harness: str, stdout_text: str) -> dict[str, Any]:
    """Parse stream-json / jsonl stdout into structured session_id, final_text, events, and usage."""
    session_id: Optional[str] = None
    final_chunks: list[str] = []
    agy_deltas: list[str] = []
    result_text: Optional[str] = None
    events: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    plain_lines: list[str] = []

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            plain_lines.append(line)
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            plain_lines.append(line)
            continue
        if not isinstance(obj, dict):
            continue

        # Session ID extraction across harnesses
        for key in ("session_id", "sessionId", "thread_id", "conversation_id"):
            if obj.get(key) and not session_id:
                session_id = str(obj[key])
        if not session_id:
            for nested_key in ("result", "step_update"):
                nested = obj.get(nested_key)
                if isinstance(nested, dict) and nested.get("conversation_id"):
                    session_id = str(nested["conversation_id"])
                    break

        etype = obj.get("type", "")

        if harness == "claude":
            if etype == "assistant":
                msg = obj.get("message") or {}
                txt = _extract_claude_text(msg)
                if txt:
                    final_chunks.append(txt)
                    events.append({"type": "assistant", "detail": txt[:200]})
                for blk in msg.get("content", []) if isinstance(msg.get("content"), list) else []:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        events.append({"type": "tool_use", "name": blk.get("name"), "detail": str(blk.get("input", ""))[:160]})
                if isinstance(msg.get("usage"), dict):
                    usage = msg["usage"]
            elif etype == "result":
                if obj.get("result"):
                    result_text = str(obj["result"])
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if obj.get("total_cost_usd") is not None:
                    usage["cost_usd"] = obj["total_cost_usd"]
                events.append({"type": "result", "is_error": bool(obj.get("is_error"))})

        elif harness == "codex":
            if etype == "item.completed":
                item = obj.get("item") or {}
                itype = item.get("type", "")
                if itype in ("agent_message", "message"):
                    txt = item.get("text") or ""
                    if txt:
                        final_chunks.append(txt)
                        events.append({"type": "message", "detail": txt[:200]})
                elif itype in ("command_execution", "mcp_tool_call", "file_change"):
                    events.append({"type": itype, "detail": str(item.get("command") or item.get("tool") or item.get("changes") or "")[:160]})
            elif etype == "turn.completed":
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                events.append({"type": "turn.completed"})

        elif harness == "dsh":
            # DeepSeek Harness --json events
            msg = obj.get("message") or obj.get("text") or obj.get("content") or obj.get("result")
            if etype in ("assistant", "final", "result", "message", "agent_message") and msg:
                txt = str(msg)
                final_chunks.append(txt)
                events.append({"type": etype, "detail": txt[:200]})
            elif etype:
                events.append({"type": etype, "detail": json.dumps(obj, ensure_ascii=False)[:160]})
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]

        elif harness == "agy":
            ev = obj.get("event") or etype
            if ev == "init":
                init_d = obj.get("init") if isinstance(obj.get("init"), dict) else {}
                events.append({"type": "init", "detail": str(init_d.get("permission_mode", ""))})
            elif ev == "step_update":
                su = obj.get("step_update") if isinstance(obj.get("step_update"), dict) else {}
                st = su.get("step_type", "")
                state = su.get("state", "")
                if st == "tool" and state == "DONE":
                    tinfo = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                    events.append({
                        "type": "tool",
                        "name": su.get("tool_name"),
                        "detail": str(tinfo.get("parameters", ""))[:160],
                    })
                elif st == "agent_response" and su.get("text_delta"):
                    agy_deltas.append(str(su["text_delta"]))
            elif ev == "result":
                res_raw = obj.get("result")
                if isinstance(res_raw, dict):
                    status_val = str(res_raw.get("status") or "")
                    resp_txt = res_raw.get("response")
                    err_txt = res_raw.get("error")
                    if resp_txt:
                        result_text = str(resp_txt)
                    elif err_txt:
                        result_text = f"[ERROR: {status_val}] {err_txt}"
                    else:
                        result_text = ""
                    if isinstance(res_raw.get("usage"), dict):
                        usage = res_raw["usage"]
                    events.append({
                        "type": "result",
                        "status": status_val,
                        "is_error": status_val not in ("SUCCESS", ""),
                    })
                elif isinstance(res_raw, str):
                    result_text = res_raw
                    events.append({"type": "result", "is_error": False})
            elif ev in ("assistant", "message", "final"):
                txt = obj.get("text") or obj.get("content")
                if isinstance(txt, str) and txt:
                    final_chunks.append(txt)
                    events.append({"type": ev, "detail": txt[:180]})
            if isinstance(obj.get("usage"), dict) and not usage:
                usage = obj["usage"]

    if result_text is not None:
        final_text = result_text
    elif agy_deltas:
        final_text = "".join(agy_deltas)
    elif final_chunks:
        final_text = "\n".join(final_chunks)
    else:
        final_text = "\n".join(plain_lines)
    return {
        "session_id": session_id,
        "final_text": final_text.strip(),
        "events": events,
        "usage": usage,
        "plain_lines": plain_lines,
    }
