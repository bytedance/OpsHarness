# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for the Codex observability backend.

Uses a tiny synthetic Codex rollout JSONL (the real ~/.codex/sessions schema) to
verify: block segmentation (tracked-only vs --all-turns), call_id tool pairing,
exit-code → is_error mapping, encrypted-reasoning handling, and trajectory schema
parity with the Claude backend's contract.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# observability/ is a flat-module dir (no package) — put it on the path.
_OBS = Path(__file__).resolve().parents[2] / "observability"
sys.path.insert(0, str(_OBS))

import codex_backend as cb  # noqa: E402


def _row(ts: str, rtype: str, payload: dict) -> dict:
    return {"timestamp": ts, "type": rtype, "payload": payload}


# A minimal but representative Codex rollout: one tracked turn ($diagnose) with
# reasoning + assistant text + two exec_command calls (one ok, one failing) + one
# apply_patch, then a second, non-tracked user turn.
_ROLLOUT = [
    _row("2026-06-01T00:00:00.000Z", "session_meta",
         {"id": "sess-abc", "cwd": "/tmp/proj", "cli_version": "0.130.0",
          "model_provider": "openai"}),
    _row("2026-06-01T00:00:00.500Z", "response_item",
         {"type": "message", "role": "developer",
          "content": [{"type": "input_text", "text": "<permissions instructions>…"}]}),
    _row("2026-06-01T00:00:01.000Z", "event_msg",
         {"type": "user_message",
          "message": "$diagnose 2021-03-04 18:00 to 18:30, latency spike"}),
    _row("2026-06-01T00:00:03.000Z", "response_item",
         {"type": "reasoning", "summary": [], "content": None,
          "encrypted_content": "gAAAA…"}),
    _row("2026-06-01T00:00:05.000Z", "response_item",
         {"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "Checking success_rate."}]}),
    _row("2026-06-01T00:00:06.000Z", "response_item",
         {"type": "function_call", "name": "exec_command",
          "arguments": json.dumps({"cmd": "python tools/_utils.py"}),
          "call_id": "call_1"}),
    _row("2026-06-01T00:00:08.000Z", "response_item",
         {"type": "function_call_output", "call_id": "call_1", "output": "ok"}),
    _row("2026-06-01T00:00:08.100Z", "event_msg",
         {"type": "exec_command_end", "call_id": "call_1", "exit_code": 0}),
    _row("2026-06-01T00:00:09.000Z", "response_item",
         {"type": "function_call", "name": "exec_command",
          "arguments": json.dumps({"cmd": "false"}), "call_id": "call_2"}),
    _row("2026-06-01T00:00:10.000Z", "response_item",
         {"type": "function_call_output", "call_id": "call_2", "output": "boom"}),
    _row("2026-06-01T00:00:10.100Z", "event_msg",
         {"type": "exec_command_end", "call_id": "call_2", "exit_code": 1}),
    _row("2026-06-01T00:00:11.000Z", "response_item",
         {"type": "custom_tool_call", "status": "completed", "name": "apply_patch",
          "input": "*** Begin Patch\n*** Add File: a.txt\n+x", "call_id": "call_3"}),
    _row("2026-06-01T00:00:12.000Z", "response_item",
         {"type": "custom_tool_call_output", "call_id": "call_3",
          "output": json.dumps({"output": "Success"})}),
    # Second, non-tracked user turn.
    _row("2026-06-01T00:00:20.000Z", "event_msg",
         {"type": "user_message", "message": "thanks, what's next?"}),
    _row("2026-06-01T00:00:22.000Z", "response_item",
         {"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "Next steps…"}]}),
]


@pytest.fixture
def rollout_file(tmp_path: Path) -> Path:
    p = tmp_path / "rollout-2026-06-01T00-00-00-sess-abc.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _ROLLOUT), encoding="utf-8")
    return p


_SCHEMA_KEYS = {
    "schema_version", "trajectory_id", "session_id", "project_dir", "block_index",
    "skill", "command", "command_args", "language", "model", "start_time",
    "end_time", "duration_ms", "stats", "final_text", "events",
}


def test_tracked_only_segmentation(rollout_file: Path) -> None:
    trajs = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")
    # Only the $diagnose turn opens a block by default.
    assert len(trajs) == 1
    assert trajs[0]["skill"] == "diagnose"
    assert trajs[0]["command"] == "$diagnose"


def test_schema_parity(rollout_file: Path) -> None:
    t = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")[0]
    assert _SCHEMA_KEYS <= set(t.keys())
    assert t["agent"] == "codex"
    kinds = [e["kind"] for e in t["events"]]
    assert kinds[0] == "user_command"
    assert "thinking" in kinds and "text" in kinds and "tool_call" in kinds


def test_tool_pairing_and_error_mapping(rollout_file: Path) -> None:
    t = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")[0]
    calls = {e["tool_use_id"]: e for e in t["events"] if e["kind"] == "tool_call"}
    assert set(calls) == {"call_1", "call_2", "call_3"}
    # Outputs paired by call_id.
    assert calls["call_1"]["output"] == "ok"
    assert calls["call_3"]["output"] == json.dumps({"output": "Success"})
    # exit_code drives is_error.
    assert calls["call_1"]["is_error"] is False
    assert calls["call_2"]["is_error"] is True
    assert calls["call_3"]["is_error"] is False  # no exec_command_end → not an error
    # Tool-call duration spans function_call → its output row.
    assert calls["call_1"]["duration_ms"] == 2000


def test_encrypted_reasoning_not_recorded(rollout_file: Path) -> None:
    t = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")[0]
    think = next(e for e in t["events"] if e["kind"] == "thinking")
    assert think["content_recorded"] is False
    assert think["text"] == ""


def test_stats(rollout_file: Path) -> None:
    t = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")[0]
    s = t["stats"]
    assert s["n_tool_calls"] == 3
    assert s["n_tool_errors"] == 1
    assert s["n_thinking"] == 1
    assert s["n_text"] >= 1
    assert s["tool_counts"] == {"exec_command": 2, "apply_patch": 1}


def test_all_turns_includes_untracked(rollout_file: Path) -> None:
    trajs = cb.extract_trajectories(
        rollout_file, "sess-abc", "/tmp/proj", include_all_turns=True)
    assert len(trajs) == 2
    assert trajs[0]["skill"] == "diagnose"
    assert trajs[1]["skill"] == "turn"


def test_resolve_session_by_cwd(tmp_path: Path, monkeypatch) -> None:
    # Lay out ~/.codex/sessions/<date>/rollout-*.jsonl and resolve by cwd.
    root = tmp_path / "sessions"
    day = root / "2026" / "06" / "01"
    day.mkdir(parents=True)
    f = day / "rollout-2026-06-01T00-00-00-sess-abc.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in _ROLLOUT), encoding="utf-8")

    monkeypatch.setattr(cb, "sessions_root", lambda: root)

    jsonl_path, sid, project_dir = cb.resolve_session(cwd="/tmp/proj")
    assert jsonl_path == f
    assert sid == "sess-abc"
    assert str(project_dir) == "/tmp/proj"

    # By session id, too.
    jsonl_path2, sid2, _ = cb.resolve_session(session_id="sess-abc")
    assert jsonl_path2 == f and sid2 == "sess-abc"

    with pytest.raises(FileNotFoundError):
        cb.resolve_session(cwd="/no/such/dir")


@pytest.mark.parametrize("option", [[], ["--no-push"], ["--push"]])
def test_export_is_opt_in(option, monkeypatch, tmp_path, rollout_file, capsys):
    from observability import run as runner

    calls = []
    monkeypatch.setattr(runner.agents, "get_backend", lambda *a, **kw: cb)
    monkeypatch.setattr(cb, "resolve_session", lambda **kw: (rollout_file, "demo", tmp_path))
    monkeypatch.setattr(runner.jaeger, "ensure_jaeger",
                        lambda *a, **kw: calls.append("ensure") or {})
    monkeypatch.setattr(runner.otel_export, "push_to_jaeger",
                        lambda *a, **kw: calls.append("push") or (True, "ok"))
    args = ["--agent", "codex", "--out-dir", str(tmp_path), "--json", *option]
    assert runner.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert list((tmp_path / "demo" / "otel").glob("*.otlp.json"))
    assert summary["push"]["attempted"] == (option == ["--push"])
    assert calls == (["ensure", "push"] if option == ["--push"] else [])


@pytest.mark.parametrize("prompt", [
    "$evaluate sess-1 /path/to/truth",
    "$evolve last 10 diagnoses",
    "$apply stage-1",
    "$verify stage-1",
    "Can you explain what $verify does before we start?",
    "$observability",
])
def test_non_default_skills_do_not_open_tracked_blocks(prompt: str) -> None:
    rows = [
        _row("2026-06-01T00:00:00.000Z", "event_msg", {"type": "user_message", "message": prompt}),
        _row("2026-06-01T00:00:02.000Z", "response_item",
             {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "Done."}]}),
        _row("2026-06-01T00:00:03.000Z", "event_msg",
             {"type": "user_message", "message": "$diagnose window A"}),
        _row("2026-06-01T00:00:04.000Z", "response_item",
             {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "{}"}]}),
    ]
    blocks = cb.segment_blocks(rows)
    assert len(blocks) == 1
    assert blocks[0]["skill"] == "diagnose"
    assert blocks[0]["command_text"] == "$diagnose window A"


def test_mixed_session_only_exports_tracked_skills_locally_and_to_otlp(
    monkeypatch, tmp_path: Path, capsys,
) -> None:
    from observability import run as runner

    rows = [
        _row("2026-06-01T00:00:00.000Z", "session_meta",
             {"id": "sess-mixed", "cwd": "/tmp/proj", "model": "gpt-test"}),
        _row("2026-06-01T00:00:01.000Z", "event_msg",
             {"type": "user_message", "message": "$diagnose window A"}),
        _row("2026-06-01T00:00:02.000Z", "response_item",
             {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "diagnosis output"}]}),
        _row("2026-06-01T00:00:03.000Z", "event_msg",
             {"type": "user_message", "message": "$evaluate sess-mixed /tmp/gt"}),
        _row("2026-06-01T00:00:04.000Z", "response_item",
             {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "CORRECTION_MARKER_SECRET"}]}),
        _row("2026-06-01T00:00:05.000Z", "event_msg",
             {"type": "user_message", "message": "$verify stage-1"}),
        _row("2026-06-01T00:00:06.000Z", "response_item",
             {"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "VERIFIER_MARKER_SECRET"}]}),
    ]
    rollout = tmp_path / "rollout-mixed.jsonl"
    rollout.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    pushed_payloads: list[dict] = []
    monkeypatch.setattr(runner.agents, "get_backend", lambda *a, **kw: cb)
    monkeypatch.setattr(cb, "resolve_session", lambda **kw: (rollout, "sess-mixed", tmp_path))
    monkeypatch.setattr(runner.jaeger, "ensure_jaeger", lambda *a, **kw: {"status": "reachable"})
    monkeypatch.setattr(
        runner.otel_export, "push_to_jaeger",
        lambda payload, **kw: pushed_payloads.append(payload) or (True, "HTTP 200"),
    )

    out_root = tmp_path / "out"
    assert runner.main(["--agent", "codex", "--out-dir", str(out_root), "--push", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_trajectories"] == 1

    written = sorted(p.relative_to(out_root / "sess-mixed").as_posix()
                     for p in (out_root / "sess-mixed").rglob("*") if p.is_file())
    assert written == [
        "otel/trajectory_01_diagnose.otlp.json",
        "trajectory_01_diagnose.json",
        "trajectory_01_diagnose.md",
    ]
    for rel in written:
        text = (out_root / "sess-mixed" / rel).read_text(encoding="utf-8")
        assert "CORRECTION_MARKER_SECRET" not in text
        assert "VERIFIER_MARKER_SECRET" not in text

    assert len(pushed_payloads) == 1
    payload_text = json.dumps(pushed_payloads[0])
    assert "CORRECTION_MARKER_SECRET" not in payload_text
    assert "VERIFIER_MARKER_SECRET" not in payload_text


def _timed_row(time: str, kind: str, **fields) -> dict:
    row_type = "event_msg" if kind == "user_message" else "response_item"
    return _row(f"2026-06-01T{time}", row_type, {"type": kind, **fields})


def _extract_timeline(tmp_path: Path, rows: list[dict]) -> list[dict]:
    rollout = tmp_path / "rollout-clock.jsonl"
    rollout.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return cb.extract_trajectories(rollout, "sess-clock", "/tmp/proj")


def test_tool_output_advances_timeline_cursor(tmp_path: Path) -> None:
    (traj,) = _extract_timeline(tmp_path, [
        _timed_row("00:00:01Z", "user_message", message="$diagnose window"),
        _timed_row("00:00:02Z", "function_call", name="exec_command", call_id="c1",
                   arguments=json.dumps({"cmd": "sleep 3"})),
        _timed_row("00:00:05Z", "function_call_output", call_id="c1", output="ok"),
        _timed_row("00:00:06Z", "message", role="assistant",
                   content=[{"type": "output_text", "text": "Finished."}]),
        _timed_row("00:00:07Z", "custom_tool_call", name="apply_patch", call_id="c2",
                   input="*** Begin Patch"),
        _timed_row("00:00:10Z", "custom_tool_call_output", call_id="c2", output="ok"),
    ])
    text_ev = next(e for e in traj["events"] if e["kind"] == "text")
    assert text_ev["start_time"] == "2026-06-01T00:00:05+00:00"
    assert text_ev["duration_ms"] == 1000
    assert traj["end_time"] == "2026-06-01T00:00:10+00:00"
    assert traj["duration_ms"] == 9000


@pytest.mark.parametrize("kind", ["function_call", "custom_tool_call"])
def test_late_output_only_extends_the_calling_turn(tmp_path: Path, kind: str) -> None:
    first, second = _extract_timeline(tmp_path, [
        _timed_row("00:00:01Z", "user_message", message="$diagnose A"),
        _timed_row("00:00:02Z", kind, call_id="a"),
        _timed_row("00:00:03Z", "user_message", message="$diagnose B"),
        _timed_row("00:00:03.500Z", f"{kind}_output", call_id="orphan", output="unrelated"),
        _timed_row("00:00:04Z", "message", role="assistant",
                   content=[{"type": "output_text", "text": "B"}]),
        _timed_row("00:00:08Z", f"{kind}_output", call_id="a", output="result A"),
    ])
    tool = first["events"][-1]
    assert tool["output"] == "result A"
    assert first["end_time"] == tool["end_time"] == "2026-06-01T00:00:08+00:00"
    assert first["duration_ms"] == 7000
    assert second["stats"]["n_tool_calls"] == 0
    assert second["duration_ms"] == second["events"][-1]["duration_ms"] == 1000


def test_reordered_timestamps_keep_json_and_otlp_spans_nonnegative(tmp_path: Path) -> None:
    import otel_export

    (traj,) = _extract_timeline(tmp_path, [
        _timed_row("00:00:01Z", "user_message", message="$diagnose A"),
        _timed_row("00:00:02Z", "function_call", call_id="a"),
        _timed_row("00:00:08Z", "function_call_output", call_id="a"),
        _timed_row("00:00:06Z", "message", role="assistant",
                   content=[{"type": "output_text", "text": "A"}]),
        _timed_row("00:00:07Z", "reasoning"),
        _timed_row("00:00:09Z", "custom_tool_call", call_id="b"),
        _timed_row("00:00:05Z", "custom_tool_call_output", call_id="b"),
        _timed_row("00:00:10Z", "reasoning"),
    ])
    _, first_tool, text, thinking, second_tool, last = traj["events"]
    assert text["start_time"] == thinking["start_time"] == first_tool["end_time"]
    for event in (text, thinking, second_tool):
        assert event["start_time"] == event["end_time"]
        assert event["duration_ms"] == 0
    assert second_tool["result_time"] == "2026-06-01T00:00:05+00:00"
    assert last["duration_ms"] == 1000
    spans = otel_export.trajectory_to_resource_spans(traj)["scopeSpans"][0]["spans"]
    for span in spans:
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])


def test_parallel_calls_advance_generation_as_results_arrive(tmp_path: Path) -> None:
    (traj,) = _extract_timeline(tmp_path, [
        _timed_row("00:00:01Z", "user_message", message="$diagnose A"),
        _timed_row("00:00:02Z", "function_call", call_id="a"),
        _timed_row("00:00:03Z", "function_call", call_id="b"),
        _timed_row("00:00:04Z", "function_call_output", call_id="b"),
        _timed_row("00:00:06Z", "reasoning"),
        _timed_row("00:00:08Z", "function_call_output", call_id="a"),
        _timed_row("00:00:09Z", "reasoning"),
    ])
    assert [e["duration_ms"] for e in traj["events"]] == [0, 6000, 1000, 2000, 1000]


def test_missing_timezone_is_utc_alongside_explicit_offsets(tmp_path: Path) -> None:
    (traj,) = _extract_timeline(tmp_path, [
        _timed_row("08:00:01+08:00", "user_message", message="$diagnose A"),
        _timed_row("00:00:02", "function_call", call_id="a"),
        _timed_row("00:00:05Z", "function_call_output", call_id="a"),
        _timed_row("00:00:06", "reasoning"),
    ])
    assert traj["events"][1]["start_time"] == "2026-06-01T00:00:02+00:00"
    assert [e["duration_ms"] for e in traj["events"]] == [0, 3000, 1000]
    assert traj["duration_ms"] == 5000


def test_missing_timestamp_preserves_unknown_duration_and_cursor(tmp_path: Path) -> None:
    (traj,) = _extract_timeline(tmp_path, [
        _timed_row("00:00:01Z", "user_message", message="$diagnose A"),
        {"type": "response_item", "payload": {"type": "reasoning"}},
        _timed_row("00:00:03Z", "reasoning"),
    ])
    _, missing, following = traj["events"]
    assert missing["end_time"] is None
    assert missing["duration_ms"] is None
    assert following["duration_ms"] == 2000


def test_claude_extract_preserves_cursor_on_missing_assistant_timestamp(tmp_path: Path) -> None:
    import extract

    rows = [
        {"type": "user", "timestamp": "2026-06-01T00:00:01Z",
         "message": {"content": "<command-name>/ops-harness:diagnose</command-name><command-args>demo</command-args>"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "step 1"}]}},
        {"type": "assistant", "timestamp": "2026-06-01T00:00:04Z",
         "message": {"content": [{"type": "text", "text": "step 2"}]}},
    ]
    rollout = tmp_path / "claude.jsonl"
    rollout.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    (traj,) = extract.extract_trajectories(rollout, "claude-1", "/tmp/proj")
    texts = [e for e in traj["events"] if e["kind"] == "text"]
    assert texts[1]["start_time"] == "2026-06-01T00:00:01+00:00"
    assert texts[1]["duration_ms"] == 3000


def test_markdown_report_falls_back_on_unknown_language(rollout_file: Path) -> None:
    import markdown_report

    (traj,) = cb.extract_trajectories(rollout_file, "sess-abc", "/tmp/proj")
    rendered = markdown_report.render_markdown(traj, lang="fr")
    assert "extended thinking not persisted" in rendered


def test_jaeger_container_running_matches_exact_name(monkeypatch) -> None:
    import subprocess
    import jaeger

    monkeypatch.setattr(
        jaeger, "_run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "my-jaeger-sidecar\n", ""),
    )
    assert jaeger.jaeger_container_running() is False

    monkeypatch.setattr(
        jaeger, "_run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "jaeger\n", "daemon down"),
    )
    assert jaeger.jaeger_container_running() is False

    monkeypatch.setattr(
        jaeger, "_run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "jaeger\n", ""),
    )
    assert jaeger.jaeger_container_running() is True
