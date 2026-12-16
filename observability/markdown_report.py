# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Render a trajectory dict into a human-readable Markdown summary.

This produces a complete, detailed baseline report (metadata, tool-call table,
full event timeline, final output) in the user's language. The observability
skill can then enrich it with diagnostic narrative — this module guarantees a
useful document exists even without further model work.
"""

from __future__ import annotations

import json

# Minimal i18n: only the two languages detect_lang emits.
_L = {
    "zh": {
        "title": "诊断轨迹总结",
        "meta": "概览",
        "skill": "技能", "command": "命令", "session": "会话",
        "start": "开始时间", "end": "结束时间", "duration": "总时长",
        "model": "模型", "lang": "语言",
        "events": "事件数", "tools": "工具调用", "thinking": "推理步数",
        "errors": "工具错误", "tokens": "输出 token",
        "tooltable": "工具调用统计", "tool": "工具", "count": "次数",
        "timeline": "完整事件时间线",
        "final": "最终输出",
        "reasoning": "推理", "text_out": "文本", "user_msg": "用户消息",
        "command_ev": "命令", "system_ev": "系统", "tool_call": "工具调用",
        "input": "输入", "output": "输出", "error_flag": "错误",
        "no_events": "（无事件）",
    },
    "en": {
        "title": "Diagnosis Trajectory Summary",
        "meta": "Overview",
        "skill": "Skill", "command": "Command", "session": "Session",
        "start": "Start", "end": "End", "duration": "Duration",
        "model": "Model", "lang": "Language",
        "events": "Events", "tools": "Tool calls", "thinking": "Reasoning steps",
        "errors": "Tool errors", "tokens": "Output tokens",
        "tooltable": "Tool-call breakdown", "tool": "Tool", "count": "Count",
        "timeline": "Full event timeline",
        "final": "Final output",
        "reasoning": "Reasoning", "text_out": "Text", "user_msg": "User message",
        "command_ev": "Command", "system_ev": "System", "tool_call": "Tool call",
        "input": "Input", "output": "Output", "error_flag": "ERROR",
        "no_events": "(no events)",
    },
}

_REDACTED = {
    "zh": "（扩展推理内容未持久化到 rollout，仅保留时长与签名）",
    "en": "(extended thinking not persisted to the rollout — duration and signature only)",
}

_KIND_LABEL = {
    "thinking": "reasoning", "text": "text_out", "user_message": "user_msg",
    "user_command": "command_ev", "system": "system_ev", "tool_call": "tool_call",
}


def _fmt_ms(ms: int | None) -> str:
    if not ms:
        return "0s"
    s = ms / 1000
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{int(m)}m{int(s)}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h{int(m)}m"


def _clip(text: str, limit: int) -> str:
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f" …(+{len(text) - limit} chars)"


def _code_block(text: str, limit: int) -> str:
    body = _clip(text, limit)
    fence = "```"
    # avoid breaking the fence if the content itself contains backticks
    while fence in body:
        fence += "`"
    return f"{fence}\n{body}\n{fence}"


def render_markdown(traj: dict, lang: str | None = None) -> str:
    lang = lang or traj.get("language") or "en"
    t = _L.get(lang, _L["en"])
    s = traj.get("stats", {})
    out: list[str] = []

    out.append(f"# {t['title']} — `{traj['command']}`")
    out.append("")
    out.append(f"## {t['meta']}")
    out.append("")
    rows = [
        (t["skill"], traj["skill"]),
        (t["command"], f"`{traj['command']}`"),
        (t["session"], f"`{traj['session_id']}`"),
        (t["start"], traj.get("start_time") or "-"),
        (t["end"], traj.get("end_time") or "-"),
        (t["duration"], _fmt_ms(traj.get("duration_ms"))),
        (t["model"], traj.get("model") or "-"),
        (t["lang"], lang),
        (t["events"], s.get("n_events", 0)),
        (t["tools"], s.get("n_tool_calls", 0)),
        (t["thinking"], s.get("n_thinking", 0)),
        (t["errors"], s.get("n_tool_errors", 0)),
        (t["tokens"], s.get("output_tokens", 0)),
    ]
    out.append("| | |")
    out.append("|---|---|")
    for k, v in rows:
        out.append(f"| **{k}** | {v} |")
    if traj.get("command_args"):
        out.append("")
        out.append(f"> {_clip(traj['command_args'], 500)}")

    # Tool breakdown
    tc = s.get("tool_counts") or {}
    if tc:
        out.append("")
        out.append(f"## {t['tooltable']}")
        out.append("")
        out.append(f"| {t['tool']} | {t['count']} |")
        out.append("|---|---|")
        for name, cnt in sorted(tc.items(), key=lambda kv: -kv[1]):
            out.append(f"| `{name}` | {cnt} |")

    # Timeline
    out.append("")
    out.append(f"## {t['timeline']}")
    out.append("")
    if not traj["events"]:
        out.append(t["no_events"])
    for ev in traj["events"]:
        kind = ev["kind"]
        label = t[_KIND_LABEL.get(kind, "text_out")]
        dur = _fmt_ms(ev.get("duration_ms"))
        side = " · sidechain" if ev.get("is_sidechain") else ""
        header = f"### [{ev['index']}] {label} · {dur}{side}"
        out.append(header)
        out.append("")
        if kind == "tool_call":
            err = f" **{t['error_flag']}**" if ev.get("is_error") else ""
            out.append(f"**`{ev.get('tool')}`**{err}")
            out.append("")
            out.append(f"_{t['input']}_:")
            out.append(_code_block(
                json.dumps(ev.get("input"), ensure_ascii=False, indent=2), 1200))
            if ev.get("output") is not None:
                out.append("")
                out.append(f"_{t['output']}_:")
                out.append(_code_block(ev.get("output"), 1500))
        elif kind == "thinking" and not ev.get("content_recorded", True):
            out.append("_" + _REDACTED.get(lang, _REDACTED["en"]) + "_")
        elif kind in ("thinking", "text", "user_message", "user_command", "system"):
            out.append(_clip(ev.get("text", ""), 2000))
        out.append("")

    # Final output
    if traj.get("final_text"):
        out.append(f"## {t['final']}")
        out.append("")
        out.append(_clip(traj["final_text"], 4000))
        out.append("")

    return "\n".join(out)
