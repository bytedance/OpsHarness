# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Parse a Claude Code session JSONL into OpsHarness diagnosis trajectories.

A *block* is one continuous OpsHarness activity — everything from a
``/ops-harness:<skill>`` slash command up to (but not including) the next slash
command in the session. Each block becomes one *trajectory*: an ordered list of
events (user command, model reasoning, model text, tool calls + their results)
with timestamps and derived durations.

Design notes
------------
* Block boundaries come from the ``<command-name>`` markers in user messages —
  this matches "from /ops-harness:diagnose until the user's next command".
  ``attributionSkill`` on assistant rows is kept per event for cross-checking.
* Time model: an assistant row's ``timestamp`` is when that message finished
  generating. So model reasoning/text spans fall in ``[cursor, assistant_ts]``
  (the generation interval) and a tool call spans ``[assistant_ts, result_ts]``
  (the real tool execution time, taken from the paired tool_result row).
* Completeness first: full tool input and full tool output are preserved in the
  trajectory JSON. Truncation is only for human-readable summaries and OTLP
  attributes, never here.

Pure standard library — no pandas/numpy needed.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

# Slash commands that open a trajectory block. Any ops-harness command except
# observability itself counts, so future skills are picked up automatically.
_TRACKED_PREFIX = "/ops-harness:"
_SELF_SKILL = "observability"

_CMD_NAME_RE = re.compile(r"<command-name>(.*?)</command-name>", re.S)
_CMD_ARGS_RE = re.compile(r"<command-args>(.*?)</command-args>", re.S)
_CMD_MSG_RE = re.compile(r"<command-message>(.*?)</command-message>", re.S)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_rows(jsonl_path: str | Path) -> list[dict]:
    """Read a session JSONL into a list of row dicts (skips blank/garbled lines)."""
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


# --------------------------------------------------------------------------- #
# Command parsing & block segmentation
# --------------------------------------------------------------------------- #
def parse_command(row: dict) -> dict | None:
    """Return ``{name, args, message}`` if a user row is a slash command, else None."""
    if row.get("type") != "user":
        return None
    content = (row.get("message") or {}).get("content")
    if not isinstance(content, str):
        return None
    m = _CMD_NAME_RE.search(content)
    if not m:
        return None
    name = m.group(1).strip()
    args_m = _CMD_ARGS_RE.search(content)
    msg_m = _CMD_MSG_RE.search(content)
    return {
        "name": name,
        "args": (args_m.group(1).strip() if args_m else ""),
        "message": (msg_m.group(1).strip() if msg_m else ""),
    }


def _is_tracked_command(name: str) -> bool:
    if not name.startswith(_TRACKED_PREFIX):
        return False
    skill = name[len(_TRACKED_PREFIX):]
    return skill != _SELF_SKILL


def segment_blocks(rows: list[dict]) -> list[dict]:
    """Split rows into OpsHarness blocks.

    Returns a list of ``{skill, command, command_row, rows}`` dicts in session
    order. A tracked ``/ops-harness:<skill>`` command opens a block; any
    subsequent slash command (tracked or not) closes it.
    """
    blocks: list[dict] = []
    current: dict | None = None

    for row in rows:
        cmd = parse_command(row)
        if cmd is not None:
            # Any command terminates the current block.
            if current is not None:
                blocks.append(current)
                current = None
            if _is_tracked_command(cmd["name"]):
                current = {
                    "skill": cmd["name"][len(_TRACKED_PREFIX):],
                    "command": cmd,
                    "command_row": row,
                    "rows": [],
                }
            continue
        if current is not None:
            current["rows"].append(row)

    if current is not None:
        blocks.append(current)
    return blocks


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
def _parse_ts(ts: str | None) -> datetime | None:
    """Treat timestamps without an offset as UTC, independent of the export host."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except (ValueError, AttributeError):
        return None


def _ms_between(a: datetime | None, b: datetime | None) -> int | None:
    if a is None or b is None:
        return None
    return max(0, int((b - a).total_seconds() * 1000))


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


# --------------------------------------------------------------------------- #
# Content helpers
# --------------------------------------------------------------------------- #
def _summary(text: str, limit: int = 280) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + f" …(+{len(text) - limit} chars)"


def _result_to_text(result_block: dict) -> tuple[str, bool]:
    """Flatten a tool_result content into plain text + is_error flag."""
    is_error = bool(result_block.get("is_error"))
    content = result_block.get("content")
    if isinstance(content, str):
        return content, is_error
    parts: list[str] = []
    if isinstance(content, list):
        for cb in content:
            if isinstance(cb, dict):
                if cb.get("type") == "text":
                    parts.append(cb.get("text", ""))
                else:
                    parts.append(json.dumps(cb, ensure_ascii=False))
            else:
                parts.append(str(cb))
    return "\n".join(parts), is_error


def detect_lang(text: str) -> str:
    """Crude language detector — 'zh' if CJK chars are a meaningful share, else 'en'."""
    if not text:
        return "en"
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    letters = sum(1 for ch in text if ch.isalpha() and ch.isascii())
    return "zh" if cjk >= 8 or cjk > letters * 0.15 else "en"


# --------------------------------------------------------------------------- #
# Trajectory construction
# --------------------------------------------------------------------------- #
def _index_tool_results(rows: list[dict]) -> dict[str, dict]:
    """Map tool_use_id -> {text, is_error, timestamp, raw} from tool_result rows."""
    index: dict[str, dict] = {}
    for row in rows:
        if row.get("type") != "user":
            continue
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                text, is_error = _result_to_text(block)
                index[block.get("tool_use_id")] = {
                    "text": text,
                    "is_error": is_error,
                    "timestamp": row.get("timestamp"),
                    "structured": row.get("toolUseResult"),
                }
    return index


def build_trajectory(
    block: dict,
    session_id: str,
    project_dir: str | Path,
    block_index: int,
) -> dict:
    """Turn one segmented block into a structured trajectory dict."""
    command_row = block["command_row"]
    rows = block["rows"]
    all_rows = [command_row, *rows]
    tool_results = _index_tool_results(rows)

    block_start = _parse_ts(command_row.get("timestamp"))
    cursor = block_start
    events: list[dict] = []
    lang_corpus: list[str] = []
    model = None
    total_in = total_out = 0
    tool_counts: dict[str, int] = {}

    def add(ev: dict) -> None:
        ev["index"] = len(events)
        events.append(ev)

    # --- the triggering command itself ---
    cmd = block["command"]
    add({
        "kind": "user_command",
        "command": cmd["name"],
        "text": cmd["args"] or cmd["message"],
        "start_time": _iso(block_start),
        "end_time": _iso(block_start),
        "duration_ms": 0,
        "is_sidechain": bool(command_row.get("isSidechain")),
    })
    lang_corpus.append(cmd["args"] or "")

    # --- walk the rest of the block in order ---
    for row in rows:
        rtype = row.get("type")
        row_ts = _parse_ts(row.get("timestamp"))
        msg = row.get("message") or {}
        content = msg.get("content")
        is_side = bool(row.get("isSidechain"))

        if rtype == "assistant":
            if msg.get("model"):
                model = msg["model"]
            usage = msg.get("usage") or {}
            total_in += int(usage.get("input_tokens") or 0)
            total_out += int(usage.get("output_tokens") or 0)

            blocks = content if isinstance(content, list) else []
            # Reasoning/text blocks share the generation interval [cursor, row_ts].
            gen_blocks = [b for b in blocks if isinstance(b, dict)
                          and b.get("type") in ("thinking", "text")]
            n_gen = max(1, len(gen_blocks))
            gen_start = cursor
            slice_ms = _ms_between(gen_start, row_ts)
            step = (slice_ms / n_gen) if slice_ms else 0
            gi = 0

            for b in blocks:
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                if btype == "thinking":
                    s = _shift(gen_start, step * gi)
                    e = _shift(gen_start, step * (gi + 1))
                    gi += 1
                    # Claude Code rollouts keep the thinking *signature* but not
                    # the plaintext — record that the reasoning step happened
                    # (with its duration) without pretending we captured content.
                    txt = b.get("thinking", "") or ""
                    add({
                        "kind": "thinking",
                        "text": txt,
                        "content_recorded": bool(txt.strip()),
                        "start_time": _iso(s), "end_time": _iso(e),
                        "duration_ms": _ms_between(s, e),
                        "model": model, "is_sidechain": is_side,
                    })
                    lang_corpus.append(txt)
                elif btype == "text":
                    s = _shift(gen_start, step * gi)
                    e = _shift(gen_start, step * (gi + 1))
                    gi += 1
                    txt = b.get("text", "")
                    add({
                        "kind": "text",
                        "text": txt,
                        "start_time": _iso(s), "end_time": _iso(e),
                        "duration_ms": _ms_between(s, e),
                        "model": model, "is_sidechain": is_side,
                    })
                    lang_corpus.append(txt)
                elif btype == "tool_use":
                    tname = b.get("name", "?")
                    tool_counts[tname] = tool_counts.get(tname, 0) + 1
                    tuid = b.get("id")
                    res = tool_results.get(tuid)
                    result_ts = _parse_ts(res["timestamp"]) if res else None
                    end = result_ts or row_ts
                    add({
                        "kind": "tool_call",
                        "tool": tname,
                        "tool_use_id": tuid,
                        "input": b.get("input"),
                        "input_summary": _summary(json.dumps(b.get("input"), ensure_ascii=False)),
                        "output": (res["text"] if res else None),
                        "output_summary": (_summary(res["text"]) if res else None),
                        "is_error": (res["is_error"] if res else False),
                        "structured_result": (res.get("structured") if res else None),
                        "start_time": _iso(row_ts),
                        "end_time": _iso(end),
                        "duration_ms": _ms_between(row_ts, end),
                        "result_time": _iso(result_ts),
                        "model": model, "is_sidechain": is_side,
                    })
            cursor = row_ts or cursor

        elif rtype == "user":
            # isMeta user rows are framework injections (the expanded SKILL.md,
            # reminders, etc.), not real user input — never emit them as events.
            is_meta = bool(row.get("isMeta"))
            # tool_result rows just advance the clock (already attached to tools).
            if isinstance(content, list):
                has_tool_result = any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in content
                )
                texts = [] if is_meta else [
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                if texts and not has_tool_result:
                    txt = "\n".join(texts)
                    add({
                        "kind": "user_message", "text": txt,
                        "start_time": _iso(row_ts), "end_time": _iso(row_ts),
                        "duration_ms": 0, "is_sidechain": is_side,
                    })
                    lang_corpus.append(txt)
                cursor = row_ts or cursor
            elif isinstance(content, str) and content.strip() and not is_meta:
                add({
                    "kind": "user_message", "text": content,
                    "start_time": _iso(row_ts), "end_time": _iso(row_ts),
                    "duration_ms": 0, "is_sidechain": is_side,
                })
                lang_corpus.append(content)
                cursor = row_ts or cursor

        elif rtype == "system":
            txt = row.get("content") or ""
            if txt:
                add({
                    "kind": "system",
                    "text": txt,
                    "level": row.get("level"),
                    "start_time": _iso(row_ts), "end_time": _iso(row_ts),
                    "duration_ms": 0, "is_sidechain": is_side,
                })
            cursor = row_ts or cursor

    block_end = cursor or block_start
    last_text = next((e["text"] for e in reversed(events)
                      if e["kind"] == "text" and e.get("text")), "")

    return {
        "schema_version": "1.0",
        "trajectory_id": f"{session_id}__b{block_index:02d}_{block['skill']}",
        "session_id": session_id,
        "project_dir": str(project_dir),
        "block_index": block_index,
        "skill": block["skill"],
        "command": cmd["name"],
        "command_args": cmd["args"],
        "language": detect_lang(" ".join(lang_corpus)),
        "model": model,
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
            "input_tokens": total_in,
            "output_tokens": total_out,
        },
        "final_text": last_text,
        "events": events,
    }


def _shift(dt: datetime | None, ms: float) -> datetime | None:
    if dt is None:
        return None
    from datetime import timedelta
    return dt + timedelta(milliseconds=ms)


def extract_trajectories(
    jsonl_path: str | Path,
    session_id: str,
    project_dir: str | Path,
) -> list[dict]:
    """Top-level: JSONL path -> list of trajectory dicts (one per block)."""
    rows = load_rows(jsonl_path)
    blocks = segment_blocks(rows)
    return [
        build_trajectory(b, session_id, project_dir, i + 1)
        for i, b in enumerate(blocks)
    ]
