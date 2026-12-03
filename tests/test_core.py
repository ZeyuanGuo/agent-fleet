"""Unit tests for agent-fleet core behavior (no network required)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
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


def test_self_delegation_refused(monkeypatch):
    monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", " A ")
    monkeypatch.setenv("AGENT_FLEET_VISITED", "")
    with pytest.raises(RuntimeError, match="Self-delegation.*handled locally"):
        guards.check_no_self_or_cycle("A")


def test_cross_agent_cycle_refused(monkeypatch):
    monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", "A")
    monkeypatch.setenv("AGENT_FLEET_VISITED", "")
    next_visited = guards.check_no_self_or_cycle("B")
    assert next_visited == ["A"]

    monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", "B")
    monkeypatch.setenv("AGENT_FLEET_VISITED", ",".join(next_visited))
    with pytest.raises(RuntimeError, match="Cyclic cross-agent delegation"):
        guards.check_no_self_or_cycle("A")


@pytest.mark.parametrize(
    "self_target, visited, expected",
    [
        (None, None, []),
        ("  ", " , , ", []),
        (" B ", " A, , C ,", ["A", "C", "B"]),
        ("B", "A,B", ["A", "B"]),
        (None, " A, , C ,", ["A", "C"]),
    ],
)
def test_valid_delegation_history(monkeypatch, self_target, visited, expected):
    monkeypatch.delenv("AGENT_FLEET_SELF_TARGET", raising=False)
    monkeypatch.delenv("AGENT_FLEET_VISITED", raising=False)
    if self_target is not None:
        monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", self_target)
    if visited is not None:
        monkeypatch.setenv("AGENT_FLEET_VISITED", visited)
    assert guards.check_no_self_or_cycle("D") == expected


@pytest.mark.parametrize("self_target, expected", [(" A ", "A"), (" ", None), (None, None)])
def test_list_targets_identity(monkeypatch, self_target, expected):
    monkeypatch.delenv("AGENT_FLEET_SELF_TARGET", raising=False)
    if self_target is not None:
        monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", self_target)
    monkeypatch.setenv("AGENT_FLEET_VISITED", " B, , C ,")
    example = Path(__file__).resolve().parents[1] / "examples/registry.example.yaml"
    result = runner.list_targets(config_path=str(example))
    assert result["self_target"] == expected
    assert result["visited"] == ["B", "C"]


@pytest.mark.parametrize("transport", ["ssh", "ssh+sbc"])
@pytest.mark.parametrize("visited", [None, [], ["A", "B with spaces"]])
def test_remote_command_identity(transport, visited):
    target = _sample_sbc_target()
    target.transport = transport
    command = harnesses.build_remote_shell_command(target, ["claude", "task"], "~", 2, next_visited=visited)
    payload = shlex.split(command)[-1]
    assignments = shlex.split(payload.split(";", 1)[0])
    assert f"AGENT_FLEET_SELF_TARGET={target.name}" in assignments
    if visited:
        assert f"AGENT_FLEET_VISITED={','.join(visited)}" in assignments
    else:
        assert not any(item.startswith("AGENT_FLEET_VISITED=") for item in assignments)


@pytest.mark.parametrize("transport", ["local", "ssh", "ssh+sbc"])
def test_fleet_run_identity_propagation(tmp_path, monkeypatch, transport):
    monkeypatch.setenv("AGENT_FLEET_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("AGENT_FLEET_DEPTH", "0")
    monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", "A")
    monkeypatch.setenv("AGENT_FLEET_VISITED", "ancestor")
    target = _sample_sbc_target()
    target.transport = transport
    monkeypatch.setattr(runner, "load_registry", lambda _: (3, {target.name: target}, None))
    monkeypatch.setattr(runner, "_refresh_record", lambda rec, targets: rec)
    with (
        mock.patch.object(runner, "verify_sbc_status"),
        mock.patch.object(runner.subprocess, "Popen") as popen,
        mock.patch.object(runner, "build_remote_shell_command", wraps=harnesses.build_remote_shell_command) as build_remote,
    ):
        popen.return_value.pid = 12345
        runner.fleet_run(target.name, "task", cwd=str(tmp_path))
    if transport == "local":
        env = popen.call_args.kwargs["env"]
        assert env["AGENT_FLEET_SELF_TARGET"] == target.name
        assert env["AGENT_FLEET_VISITED"] == "ancestor,A"
    else:
        assert build_remote.call_args.kwargs["next_visited"] == ["ancestor", "A"]


@pytest.mark.parametrize(
    "self_target, visited, message",
    [("gpu1.sbc.claude", "", "Self-delegation"), ("B", "gpu1.sbc.claude", "Cyclic")],
)
def test_fleet_run_refuses_before_launch(monkeypatch, self_target, visited, message):
    monkeypatch.setenv("AGENT_FLEET_DEPTH", "0")
    monkeypatch.setenv("AGENT_FLEET_SELF_TARGET", self_target)
    monkeypatch.setenv("AGENT_FLEET_VISITED", visited)
    target = _sample_sbc_target()
    monkeypatch.setattr(runner, "load_registry", lambda _: (3, {target.name: target}, None))
    with (
        mock.patch.object(runner, "verify_sbc_status") as verify,
        mock.patch.object(runner.subprocess, "Popen") as popen,
        pytest.raises(RuntimeError, match=message),
    ):
        runner.fleet_run(target.name, "task")
    verify.assert_not_called()
    popen.assert_not_called()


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


def test_local_os_mismatch_reports_cleanly(monkeypatch):
    spec = TargetSpec(
        name="mac.codex",
        harness="codex",
        transport="local",
        binary="/Users/gzy/.local/bin/codex",
    )
    monkeypatch.setattr(runner.sys, "platform", "linux")
    probe = runner._probe_auth(spec)
    assert probe["reachable"] is False
    assert "macOS-local" in probe["auth"]


def test_fleet_gpu_unconfigured_and_invalid_action(tmp_path):
    from agent_fleet import resources

    cfg = tmp_path / "registry.yaml"
    cfg.write_text("max_recursion_depth: 2\ntargets: {}\n", encoding="utf-8")
    res = resources.fleet_gpu(action="summary", config_path=cfg)
    assert res["ok"] is False
    assert "not configured" in res["error"]

    bad = resources.fleet_gpu(action="bogus", config_path=cfg)
    assert bad["ok"] is False
    assert "Unsupported action" in bad["error"]


def test_fleet_gpu_http_primary_and_ssh_fallback(tmp_path, monkeypatch):
    from agent_fleet import resources

    cfg = tmp_path / "registry.yaml"
    cfg.write_text(
        "resources_api:\n"
        "  base_url: https://example.invalid/api/v1/agent\n"
        "  fallback_ssh_host: monitor-host\n"
        "  fallback_local_url: http://127.0.0.1:11485/api/v1/agent\n"
        "  timeout_sec: 4\n"
        "targets: {}\n",
        encoding="utf-8",
    )

    seen_req = {}

    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=None):
        seen_req["url"] = req.full_url
        seen_req["ua"] = req.get_header("User-agent")
        seen_req["timeout"] = timeout
        return _FakeResp({"data_fresh": True, "candidates": [{"host": "gpu1"}]})

    monkeypatch.setattr(resources.urllib.request, "urlopen", _fake_urlopen)
    out = resources.fleet_gpu(
        action="recommend",
        min_vram_gb=24,
        count=1,
        prefer_group="campus,rented_48g",
        same_host=True,
        exclude_faulty=True,
        config_path=cfg,
    )
    assert out["ok"] is True
    assert out["source"] == "http"
    assert out["data"]["candidates"][0]["host"] == "gpu1"
    assert seen_req["ua"] == "agent-fleet/1.0"
    assert "min_vram_gb=24" in seen_req["url"]
    assert "same_host=true" in seen_req["url"]
    assert "prefer_group=campus%2Crented_48g" in seen_req["url"]

    def _fail_urlopen(req, timeout=None):
        raise OSError("403 blocked")

    monkeypatch.setattr(resources.urllib.request, "urlopen", _fail_urlopen)

    class _FakeProc:
        returncode = 0
        stdout = json.dumps({"data_fresh": True, "groups": []})
        stderr = ""

    seen_cmd = {}

    def _fake_run(cmd, **kwargs):
        seen_cmd["cmd"] = cmd
        return _FakeProc()

    monkeypatch.setattr(resources.subprocess, "run", _fake_run)
    fb = resources.fleet_gpu(action="summary", detail="compact", config_path=cfg)
    assert fb["ok"] is True
    assert fb["source"] == "ssh_fallback"
    assert "http_error" in fb
    assert "monitor-host" in seen_cmd["cmd"]
    assert "http://127.0.0.1:11485/api/v1/agent/summary?detail=compact" in seen_cmd["cmd"][-1]
