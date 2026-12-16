# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Codex observability backend.

Locate and parse OpenAI Codex CLI session rollouts into the SAME trajectory dict
contract the Claude backend produces — so ``markdown_report``, ``otel_export`` and the
observability skill consume both agents identically.

Codex stores one rollout JSONL per session under::

    ~/.codex/sessions/YYYY/MM/DD/rollout-<ts>-<session-id>.jsonl

Every line is ``{"timestamp", "type", "payload"}`` with ``type`` in
``{session_meta, response_item, event_msg, turn_context}``:

* ``session_meta``  — first line: ``payload.{id, cwd, cli_version, ...}``.
* ``response_item`` — the canonical content stream; ``payload.type`` is one of
  ``message`` (role developer/user/assistant), ``reasoning`` (encrypted — plaintext
  not persisted, like Claude's thinking signature), ``function_call`` /
  ``function_call_output`` and ``custom_tool_call`` / ``custom_tool_call_output``
  (flat, paired by ``call_id``).
* ``event_msg``     — UI/telemetry side-channel: ``user_message`` (the real typed
  prompt — our block anchor), ``agent_message`` (a duplicate of the assistant
  ``message`` — skipped), ``token_count``, ``exec_command_end`` (has ``exit_code`` →
  tool error), ``task_started`` / ``task_complete``, etc.

Block model: Codex has no ``/ops-harness:<skill>`` slash command, so a *block* is one
user turn — from an ``event_msg.user_message`` up to the next. By default (parity with
the Claude backend) only turns that explicitly invoke a tracked OpsHarness skill
(``$diagnose`` / ``$setup`` / ``$register-tool``, or the ``ops-harness:<skill>`` form)
open a block; pass ``include_all_turns=True`` to emit every user turn.

Pure standard library.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

# Reuse the shared, agent-neutral helpers from the Claude extractor (stdlib-only).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import (  # noqa: E402
    _iso, _ms_between, _parse_ts, _summary, detect_lang,
)

AGENT = "codex"

_TRACKED_SKILLS = {"setup", "diagnose", "register-tool"}
_SELF_SKILL = "observability"
_ALL_SKILLS = _TRACKED_SKILLS | {_SELF_SKILL}

# Explicit OpsHarness skill invocation in a Codex prompt: ``$diagnose``,
# ``$ops-harness-diagnose``, ``/ops-harness:diagnose`` or ``ops-harness:diagnose``.
_INVOKE_RE = re.compile(
    r"(?:\$(?:ops-harness-)?|/?ops-harness:)(" + "|".join(sorted(_ALL_SKILLS, key=len, reverse=True)) + r")\b"
)


# --------------------------------------------------------------------------- #
# Session location
# --------------------------------------------------------------------------- #
def sessions_root() -> Path:
    """Root that holds the dated rollout tree: ``~/.codex/sessions``."""
    return Path.home() / ".codex" / "sessions"


def _all_rollouts(root: Path) -> list[Path]:
    """All rollout files, newest first by mtime."""
    files = [p for p in root.rglob("rollout-*.jsonl") if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _read_session_meta(jsonl_path: Path) -> dict:
    """Return the ``session_meta`` payload (first line), or ``{}``."""
    try:
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("type") == "session_meta":
                    return row.get("payload") or {}
                return {}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def resolve_session(
    session_id: str | None = None,
    project: str | None = None,
    cwd: str | None = None,
) -> tuple[Path, str, Path]:
    """Resolve a Codex session to ``(jsonl_path, session_id, project_dir)``.

    ``session_id`` matches the rollout's UUID (filename suffix or ``session_meta.id``).
    Otherwise the newest rollout whose ``session_meta.cwd`` equals the target working
    directory (``project`` if given, else ``cwd``/current dir) is used — that is the
    live session while a skill runs. ``project_dir`` is the session's own ``cwd``.
    """
    root = sessions_root()
    if not root.is_dir():
        raise FileNotFoundError(
            f"No Codex sessions directory at {root}. Is Codex installed / has it run?")

    rollouts = _all_rollouts(root)
    if not rollouts:
        raise FileNotFoundError(f"No rollout-*.jsonl sessions found under {root}.")

    if session_id:
        for p in rollouts:
            meta = _read_session_meta(p)
            if meta.get("id") == session_id or session_id in p.name:
                proj = Path(meta.get("cwd") or root)
                return p, (meta.get("id") or session_id), proj
        raise FileNotFoundError(f"No Codex session matching id {session_id!r} under {root}.")

    target = project or cwd
    if target is None:
        import os
        target = os.getcwd()
    target = str(Path(target))

    for p in rollouts:  # newest first
        meta = _read_session_meta(p)
        if str(Path(meta.get("cwd") or "")) == target:
            return p, (meta.get("id") or p.stem), Path(meta.get("cwd") or target)

    raise FileNotFoundError(
        f"No Codex session whose cwd is {target!r} under {root}. "
        "Pass --session-id explicitly, or --cwd / --project for the right directory.")


# --------------------------------------------------------------------------- #
# Loading & block segmentation
# --------------------------------------------------------------------------- #
def load_rows(jsonl_path: str | Path) -> list[dict]:
    """Read a rollout JSONL into row dicts (skips blank/garbled lines)."""
    rows: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _user_text(row: dict) -> str | None:
    """Read either Codex user event format, excluding injected user-role context."""
    if row.get("type") != "event_msg":
        return None
    p = row.get("payload") or {}
    if p.get("type") == "item_completed":
        item = p.get("item") or {}
        if item.get("type") == "UserMessage":
            return _assistant_text(item)
    if p.get("type") != "user_message":
        return None
    return p.get("message") or ""


def _infer_skill(text: str) -> str | None:
    """First explicitly-invoked OpsHarness skill in a prompt, else None."""
    m = _INVOKE_RE.search(text or "")
    return m.group(1) if m else None


def segment_blocks(rows: list[dict], include_all_turns: bool = False) -> list[dict]:
    """Split rows into per-user-turn blocks.

    Returns ``{skill, command, command_text, command_row, rows}`` dicts. By default
    only turns that explicitly invoke a tracked skill open a block (parity with the
    Claude backend, which keys off ``/ops-harness:<skill>``); ``include_all_turns``
    captures every user turn (skill = inferred name or ``"turn"``).
    """
    blocks: list[dict] = []
    current: dict | None = None

    active_model = None
    fields = ("input_tokens", "output_tokens")
    previous = dict.fromkeys(fields, 0)
    start_usage = previous
    have_turn = measured = False
    for row in rows:
        if row.get("type") == "event_msg" and row["payload"].get("type") == "token_count":
            info = row["payload"].get("info") or {}
            usage = info.get("total_token_usage") or {}
            if all(type(usage.get(k)) is int and usage[k] >= 0 for k in fields):
                if any(usage[k] < previous[k] for k in fields):
                    start_usage = None  # counter reset, no comparable delta
                    if current is not None:
                        current.pop("usage", None)
                if any(usage[k] > previous[k] for k in fields):
                    measured = True
                previous = usage
                if current is not None and start_usage is not None:
                    delta = {k: usage[k] - start_usage[k] for k in fields}
                    if all(v > 0 for v in delta.values()):
                        current["usage"] = delta
        if row.get("type") == "turn_context":
            active_model = row["payload"].get("model", active_model)
        utext = _user_text(row)
        if utext is not None:
            # Some releases emit both event shapes for one prompt.
            if (current and not current["rows"] and current["command_text"] == utext
                    and current["command_row"]["payload"]["type"] != row["payload"]["type"]):
                continue
            # Counters are cumulative across tracked and untracked turns. Never
            # charge a gap in measurement to the next diagnosis.
            start_usage = previous if not have_turn or measured else None
            have_turn, measured = True, False
            # A new user turn ends the previous block.
            if current is not None:
                blocks.append(current)
                current = None
            skill = _infer_skill(utext)
            tracked = skill in _TRACKED_SKILLS
            if tracked or include_all_turns:
                current = {
                    "skill": skill if (skill and skill != _SELF_SKILL) else (skill or "turn"),
                    "command": (f"${skill}" if skill else "$turn"),
                    "command_text": utext,
                    "command_row": row,
                    "turn_model": active_model,
                    "rows": [],
                }
            continue
        if current is not None:
            current["rows"].append(row)

    if current is not None:
        blocks.append(current)
    return blocks


# --------------------------------------------------------------------------- #
# Tool-output / error indexing
# --------------------------------------------------------------------------- #
def _stringify_output(output) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list) and output and all(
            isinstance(p, dict) and isinstance(p.get("text"), str) for p in output):
        return "".join(p["text"] for p in output)
    return json.dumps(output, ensure_ascii=False)


def _index_tool_outputs(rows: list[dict]) -> dict[str, dict]:
    """Map call_id -> {text, timestamp} from *_output response items."""
    index: dict[str, dict] = {}
    for row in rows:
        if row.get("type") != "response_item":
            continue
        p = row.get("payload") or {}
        if p.get("type") in ("function_call_output", "custom_tool_call_output"):
            cid = p.get("call_id")
            if cid:
                index[cid] = {
                    "text": _stringify_output(p.get("output")),
                    "timestamp": row.get("timestamp"),
                }
    return index


def _index_exec_ends(rows: list[dict]) -> dict[str, dict]:
    """Map call_id -> {exit_code, duration} from event_msg.exec_command_end."""
    index: dict[str, dict] = {}
    for row in rows:
        if row.get("type") != "event_msg":
            continue
        p = row.get("payload") or {}
        if p.get("type") == "exec_command_end":
            cid = p.get("call_id")
            if cid:
                index[cid] = {"exit_code": p.get("exit_code"), "duration": p.get("duration")}
    return index


# --------------------------------------------------------------------------- #
# Trajectory construction
# --------------------------------------------------------------------------- #
def _assistant_text(payload: dict) -> str:
    parts = []
    for c in payload.get("content") or []:
        if isinstance(c, dict) and c.get("type") in ("output_text", "text", "input_text"):
            parts.append(c.get("text", ""))
    return "\n".join(p for p in parts if p)


def _reasoning_text(payload: dict) -> str:
    """Plaintext reasoning if Codex kept a summary; usually empty (encrypted only)."""
    summary = payload.get("summary")
    if isinstance(summary, list):
        parts = [s.get("text", "") for s in summary
                 if isinstance(s, dict) and s.get("text")]
        if parts:
            return "\n".join(parts)
    content = payload.get("content")
    return content if isinstance(content, str) else ""


def _latest(a: datetime | None, b: datetime | None) -> datetime | None:
    """Return the later of two timestamps, ignoring missing values."""
    if a is None or b is None:
        return a or b
    return max(a, b)


def build_trajectory(
    block: dict,
    session_id: str,
    project_dir: str | Path,
    block_index: int,
    model: str | None,
    tool_outputs: dict[str, dict],
    exec_ends: dict[str, dict],
) -> dict:
    """Turn one segmented user-turn block into the shared trajectory dict."""
    command_row = block["command_row"]
    rows = block["rows"]

    block_start = _parse_ts(command_row.get("timestamp"))
    cursor = block_start
    pending_results: dict[str, datetime] = {}
    events: list[dict] = []
    lang_corpus: list[str] = []
    tool_counts: dict[str, int] = {}

    def add(ev: dict) -> None:
        ev["index"] = len(events)
        events.append(ev)

    add({
        "kind": "user_command",
        "command": block["command"],
        "text": block["command_text"],
        "start_time": _iso(block_start),
        "end_time": _iso(block_start),
        "duration_ms": 0,
        "is_sidechain": False,
    })
    lang_corpus.append(block["command_text"])

    for row in rows:
        if row.get("type") != "response_item":
            continue  # event_msg / turn_context are side-channel (already indexed)
        p = row.get("payload") or {}
        ptype = p.get("type")
        row_ts = _parse_ts(row.get("timestamp"))

        if ptype in ("reasoning", "message"):
            if ptype == "message" and p.get("role") != "assistant":
                continue  # injected developer / user context
            start = cursor
            cursor = _latest(cursor, row_ts)
            end = cursor if row_ts is not None else None
            thinking = ptype == "reasoning"
            txt = _reasoning_text(p) if thinking else _assistant_text(p)
            if not thinking and not txt:
                continue
            event = {
                "kind": "thinking" if thinking else "text",
                "text": txt,
                "start_time": _iso(start), "end_time": _iso(end),
                "duration_ms": _ms_between(start, end),
                "model": model, "is_sidechain": False,
            }
            if thinking:
                event["content_recorded"] = bool(txt.strip())
            add(event)
            lang_corpus.append(txt)

        elif ptype in ("function_call", "custom_tool_call"):
            tname = p.get("name", "?")
            tool_counts[tname] = tool_counts.get(tname, 0) + 1
            cid = p.get("call_id")
            raw_input = p.get("arguments", p.get("input"))
            res = tool_outputs.get(cid)
            result_ts = _parse_ts(res["timestamp"]) if res else None
            end = _latest(row_ts, result_ts)
            if cid and result_ts is not None:
                # The index spans the session. Wait for the result row before
                # advancing generation so parallel calls can finish independently.
                pending_results[cid] = result_ts
            exit_code = (exec_ends.get(cid) or {}).get("exit_code")
            is_error = exit_code not in (0, None)
            add({
                "kind": "tool_call",
                "tool": tname,
                "tool_use_id": cid,
                "input": raw_input,
                "input_summary": _summary(
                    raw_input if isinstance(raw_input, str)
                    else json.dumps(raw_input, ensure_ascii=False)),
                "output": (res["text"] if res else None),
                "output_summary": (_summary(res["text"]) if res else None),
                "is_error": is_error,
                "exit_code": exit_code,
                "structured_result": None,
                "start_time": _iso(row_ts),
                "end_time": _iso(end),
                "duration_ms": _ms_between(row_ts, end),
                "result_time": _iso(result_ts),
                "model": model, "is_sidechain": False,
            })
            cursor = _latest(cursor, row_ts)

        elif ptype in ("function_call_output", "custom_tool_call_output"):
            # Ignore orphans and results belonging to a different turn.
            cursor = _latest(cursor, pending_results.pop(p.get("call_id"), None))

    # Results arriving after the next prompt still belong to this block's tools.
    block_end = _latest(cursor, max(pending_results.values(), default=None))
    last_text = next((e["text"] for e in reversed(events)
                      if e["kind"] == "text" and e.get("text")), "")

    return {
        "schema_version": "1.0",
        "trajectory_id": f"{session_id}__b{block_index:02d}_{block['skill']}",
        "session_id": session_id,
        "project_dir": str(project_dir),
        "block_index": block_index,
        "skill": block["skill"],
        "command": block["command"],
        "command_args": block["command_text"],
        "language": detect_lang(" ".join(lang_corpus)),
        "model": model,
        "agent": AGENT,
        "start_time": _iso(block_start),
        "end_time": _iso(block_end),
        "duration_ms": _ms_between(block_start, block_end),
        "stats": {
            "n_events": len(events),
            "n_thinking": sum(1 for e in events if e["kind"] == "thinking"),
            "n_text": sum(1 for e in events if e["kind"] == "text"),
            "n_tool_calls": sum(1 for e in events if e["kind"] == "tool_call"),
            "n_tool_errors": sum(1 for e in events
                                 if e["kind"] == "tool_call" and e.get("is_error")),
            "tool_counts": tool_counts,
            "input_tokens": block.get("usage", {}).get("input_tokens", 0),
            "output_tokens": block.get("usage", {}).get("output_tokens", 0),
        },
        "final_text": last_text,
        "events": events,
    }


def extract_trajectories(
    jsonl_path: str | Path,
    session_id: str,
    project_dir: str | Path,
    include_all_turns: bool = False,
) -> list[dict]:
    """Top-level: Codex rollout JSONL -> list of trajectory dicts (one per block)."""
    rows = load_rows(jsonl_path)
    meta = next((r.get("payload") or {} for r in rows
                 if r.get("type") == "session_meta"), {})
    model = meta.get("model") or meta.get("model_provider")
    tool_outputs = _index_tool_outputs(rows)
    exec_ends = _index_exec_ends(rows)
    blocks = segment_blocks(rows, include_all_turns=include_all_turns)
    return [
        build_trajectory(b, session_id, project_dir, i + 1,
                         b.get("turn_model") or model, tool_outputs, exec_ends)
        for i, b in enumerate(blocks)
    ]
