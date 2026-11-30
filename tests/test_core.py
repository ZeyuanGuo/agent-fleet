"""Unit tests for agent-fleet core behavior (no network required)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest

from agent_fleet import guards, harnesses, registry, runner
from agent_fleet.models import TargetSpec


def _sample_sbc_target() -> TargetSpec:
    return TargetSpec(
        name="gpu1.sbc.claude",
        harness="claude",
        transport="ssh+sbc",
        binary="claude",
        ssh_host="gpu1",
        account_label="team-account",
        required_egress="203.0.113.10",
        sandbox_user="dev",
        sandbox_home_host="/home/dev/sandbox-home",
        default_cwd="~",
    )


def test_registry_load_example(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples/registry.example.yaml"
    max_depth, targets, used = registry.load_registry(example)
    assert max_depth == 2
    assert "gpu1.sbc.claude" in targets
    assert targets["gpu1.sbc.claude"].required_egress == "203.0.113.10"
    assert used == example


def test_registry_coerces_numeric_ssh_host(tmp_path):
    cfg = tmp_path / "registry.yaml"
    cfg.write_text(
        "max_recursion_depth: 2\n"
        "targets:\n"
        "  3090.host.codex:\n"
        "    harness: codex\n"
        "    transport: ssh\n"
        "    ssh_host: 3090\n",
        encoding="utf-8",
    )
    _, targets, _ = registry.load_registry(cfg)
    assert targets["3090.host.codex"].ssh_host == "3090"
    assert isinstance(targets["3090.host.codex"].ssh_host, str)


def test_recursion_depth_guard(monkeypatch):
    monkeypatch.setenv("AGENT_FLEET_DEPTH", "0")
    assert guards.check_recursion_depth(2) == 1
    monkeypatch.setenv("AGENT_FLEET_DEPTH", "2")
    with pytest.raises(RuntimeError, match="max_recursion_depth=2"):
        guards.check_recursion_depth(2)


def test_sbc_egress_fail_closed():
    t = _sample_sbc_target()
    good = mock.Mock(returncode=0, stdout=json.dumps({
        "running": True, "exit_verified": True, "expected_exit": "203.0.113.10"
    }), stderr="")
    with mock.patch("subprocess.run", return_value=good):
        res = guards.verify_sbc_status(t)
        assert res["expected_exit"] == "203.0.113.10"

    wrong_ip = mock.Mock(returncode=0, stdout=json.dumps({
        "running": True, "exit_verified": True, "expected_exit": "198.51.100.1"
    }), stderr="")
    with mock.patch("subprocess.run", return_value=wrong_ip):
        with pytest.raises(RuntimeError, match="fail-closed"):
            guards.verify_sbc_status(t)

    not_running = mock.Mock(returncode=0, stdout=json.dumps({
        "running": False, "exit_verified": False, "expected_exit": "203.0.113.10"
    }), stderr="")
    with mock.patch("subprocess.run", return_value=not_running):
        with pytest.raises(RuntimeError, match="NOT running"):
            guards.verify_sbc_status(t)


def test_path_mapping_and_transfer_translation():
    t = _sample_sbc_target()
    assert guards.map_paths(t, "~/proj") == ("~/proj", "/home/dev/sandbox-home/proj", "~/proj")
    assert guards.map_paths(t, "/home/dev/sandbox-home/proj") == ("~/proj", "/home/dev/sandbox-home/proj", "~/proj")
    assert guards.map_paths(t, "/home/dev/foo") == ("/home/dev/foo", "/home/dev/sandbox-home/foo", "/home/dev/foo")

    assert guards.resolve_transfer_remote_path(t, "~/out.txt") == ("/home/dev/sandbox-home/out.txt", "~/out.txt")
    assert guards.resolve_transfer_remote_path(t, "/home/dev/out.txt") == ("/home/dev/sandbox-home/out.txt", "~/out.txt")


def test_prompt_wrapping_and_harness_parsers():
    wrapped = harnesses.wrap_agent_prompt("do task", "codex", "r1", raw_prompt=False)
    assert "caller=codex" in wrapped and wrapped.endswith("do task")
    assert harnesses.wrap_agent_prompt("do task", "codex", "r1", raw_prompt=True) == "do task"

    claude_log = "\n".join([
        json.dumps({"type": "system", "subtype": "init", "session_id": "sess-123"}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "hello"}]}}),
        json.dumps({"type": "result", "session_id": "sess-123", "result": "FINAL_ANS", "usage": {"input_tokens": 10, "output_tokens": 5}}),
    ])
    parsed_c = harnesses.parse_harness_output("claude", claude_log)
    assert parsed_c["session_id"] == "sess-123"
    assert parsed_c["final_text"] == "FINAL_ANS"
    assert parsed_c["usage"]["output_tokens"] == 5

    codex_log = "\n".join([
        json.dumps({"type": "thread.started", "thread_id": "thr-999"}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "CODEX_ANS"}}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 8}}),
    ])
    parsed_x = harnesses.parse_harness_output("codex", codex_log)
    assert parsed_x["session_id"] == "thr-999"
    assert parsed_x["final_text"] == "CODEX_ANS"


def test_delta_output_cursor(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FLEET_STATE_DIR", str(tmp_path))
    example = Path(__file__).resolve().parents[1] / "examples/registry.example.yaml"
    monkeypatch.setenv("AGENT_FLEET_CONFIG", str(example))

    run_dir = runner.runs_root() / "run-test-1"
    run_dir.mkdir(parents=True)
    rec = runner.RunRecord(
        run_id="run-test-1",
        target="local.codex",
        harness="codex",
        transport="local",
        origin="agent_call",
        caller="test",
        title="t",
        status="completed",
        started_at="2026-11-30T00:00:00Z",
        finished_at="2026-11-30T00:00:05Z",
        exit_code=0,
        run_dir=str(run_dir),
    )
    runner._write_meta(run_dir, rec)
    log_p = run_dir / "stdout.log"
    line1 = json.dumps({"type": "thread.started", "thread_id": "thr-1"}) + "\n"
    line2 = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "PART2"}}) + "\n"
    log_p.write_text(line1, encoding="utf-8")

    out1 = runner.fleet_output("run-test-1", view="delta", cursor=0)
    assert out1["next_cursor"] == len(line1.encode("utf-8"))

    log_p.write_text(line1 + line2, encoding="utf-8")
    out2 = runner.fleet_output("run-test-1", view="delta", cursor=out1["next_cursor"])
    assert "PART2" in out2["delta_text"]
    assert out2["next_cursor"] == len((line1 + line2).encode("utf-8"))


def test_refresh_record_completes_on_exit_code_even_with_zombie_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FLEET_STATE_DIR", str(tmp_path))
    run_dir = runner.runs_root() / "run-zombie-1"
    run_dir.mkdir(parents=True)
    (run_dir / "stdout.log").write_text("", encoding="utf-8")
    (run_dir / "exit_code").write_text("0\n", encoding="utf-8")
    rec = runner.RunRecord(
        run_id="run-zombie-1",
        target="local.codex",
        harness="codex",
        transport="local",
        origin="agent_call",
        caller="test",
        title="t",
        status="running",
        started_at="2026-11-30T00:00:00Z",
        pid=os.getpid(),
        run_dir=str(run_dir),
    )
    runner._write_meta(run_dir, rec)
    updated = runner._refresh_record(rec, {})
    assert updated.status == "completed"
    assert updated.exit_code == 0
