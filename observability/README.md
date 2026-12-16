# OpsHarness Observability

Reconstruct **diagnosis trajectories** from an agent session rollout (Claude Code
**or** Codex) and visualize them as **OpenTelemetry traces** in Jaeger.

Each agent logs one JSONL per session — Claude Code under
`~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`, Codex under
`~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`. A per-agent **backend** (selected by
`--agent`, default auto-detect) reads that log and normalizes it to one shared
trajectory contract; everything downstream is agent-agnostic.

```
session rollout (jsonl)
        │  agents.get_backend(auto|claude|codex)   detect + locate session
        ▼
   rows[]  ──  <agent>_backend     segment into blocks, build trajectories
        │      (claude_backend / codex_backend → same trajectory dict)
        ├── trajectory_NN_<skill>.json     full structured record
        ├── trajectory_NN_<skill>.md       human-readable report (markdown_report.py)
        └── otel/…otlp.json  ── otel_export.py ──►  Jaeger (OTLP/JSON over HTTP)
```

Everything here is **pure standard library** — no third-party dependencies.

## Usage

From the repo root:

```bash
python observability/run.py                          # current session (auto agent)
python observability/run.py --agent codex            # force the Codex backend
python observability/run.py --session-id <id>        # a specific session
python observability/run.py --session-id <id> --project <path-or-folder>
python observability/run.py --all-turns              # Codex: every user turn
python observability/run.py --no-push                # files only (default)
python observability/run.py --push                   # opt in to Jaeger export
python observability/run.py --lang zh                # force summary language
python observability/run.py --json                   # print only the JSON summary
```

Artifacts land in `observability/output/<session-id>/`. The runner prints a
machine-readable summary between `===OPSHARNESS_OBSERVABILITY_SUMMARY===` and
`===END_SUMMARY===`.

The user-facing entry point is the **`/ops-harness:observability`** skill, which
runs this and then writes a diagnostic narrative on top of each report.

## Blocks → trajectories

A **block** is one continuous OpsHarness activity. On **Claude Code** it runs from a
`/ops-harness:<skill>` slash command up to (but not including) the user's next slash
command — boundaries come from the `<command-name>` markers in user messages. On
**Codex** there is no slash command, so a block is one user turn (anchored on
`event_msg.user_message`); by default only turns that explicitly invoke a tracked
skill (`$diagnose` / `$setup` / `$register-tool`, or the `ops-harness:<skill>` form)
open a block, and `--all-turns` captures every user turn. One session can hold many
blocks (one `setup`, several `diagnose`) — each becomes one trajectory.

## Trajectory JSON schema

```jsonc
{
  "schema_version": "1.0",
  "trajectory_id": "<session>__bNN_<skill>",
  "session_id": "...", "project_dir": "...",
  "block_index": 1, "skill": "diagnose",
  "command": "/ops-harness:diagnose", "command_args": "...",
  "language": "zh|en", "model": "...",
  "start_time": "ISO8601", "end_time": "ISO8601", "duration_ms": 0,
  "stats": { "n_events", "n_thinking", "n_text", "n_tool_calls",
             "n_tool_errors", "tool_counts", "input_tokens", "output_tokens" },
  "final_text": "last assistant text in the block",
  "events": [
    { "index": 0, "kind": "user_command", "command": "/ops-harness:diagnose",
      "text": "...", "start_time", "end_time", "duration_ms" },
    { "index": 1, "kind": "thinking", "text": "", "content_recorded": false, ... },
    { "index": 2, "kind": "text", "text": "...", ... },
    { "index": 3, "kind": "tool_call", "tool": "Bash", "tool_use_id": "...",
      "input": {...}, "output": "...(full)", "is_error": false,
      "result_time": "...", "duration_ms": 1051, ... }
    // also: "user_message", "system"
  ]
}
```

**Completeness is the contract:** full tool inputs and full tool outputs are
preserved here. Truncation only happens in the Markdown report and in OTLP span
attributes (capped at 2 KB each), never in the JSON.

### Timing model

An assistant row's `timestamp` marks when that message *finished* generating.
Both backends interpret timestamps without a UTC offset as UTC.

- **Reasoning and text** span the interval from the current cursor to the
  assistant timestamp. Claude Code splits this interval evenly among the
  reasoning and text blocks in one message.
- **Tool calls** span the interval from invocation to the paired `tool_result`
  (Claude Code) or `function_call_output` / `custom_tool_call_output` (Codex).
  Parallel calls can overlap.

Codex advances the cursor when a result matches a call in the current turn
by `call_id`. A result that arrives after the next prompt extends the original
turn's `end_time` and `duration_ms` without affecting the new turn. Unmatched
results have no effect. If timestamps arrive out of order, the cursor never
moves backwards and spans end no earlier than they start. A tool's
`result_time` preserves the recorded timestamp even when its span is clamped.

#### Preserving frozen trajectories across timing changes

Re-running `observability/run.py` overwrites the trajectory JSON, Markdown and
OTLP files in `observability/output/<session-id>/` by default. Existing
`.label.json` files retain their original costs. Back up the session directory
or pass `--out-dir <new-dir>` when re-exporting a historical session.

To aggregate archived diagnoses, keep each trajectory and its label together.
With the dataset active, pass the trajectory paths directly. For example, if
the session files are in `archive/session/`, run

```bash
python evolve/run.py aggregate archive/session/trajectory_*_diagnose.json
```

The pattern excludes `.label.json` files. Using `--session-id` regenerates the
session in the default output directory. Aggregation reads the costs stored
in the labels, so compare durations only across labels produced from the same
timing model.

### A note on `thinking`

Neither agent persists the thinking plaintext — Claude Code keeps only the thinking
**signature**, and Codex stores reasoning as `encrypted_content` — so `thinking`
events carry `content_recorded: false` and an empty `text` (Codex also surfaces a
`reasoning.summary` when present). The step, its position, and its duration are still
captured; the hidden chain-of-thought is not available to reconstruct.

## OpenTelemetry / Jaeger

One **trace per block**. Span tree:

```
root span = command (ops-harness:diagnose)
  ├─ command:/ops-harness:diagnose      (user_command)
  ├─ thinking / text / user_message / system
  └─ tool:Bash                          (tool_call)
       └─ output                        (tool result; status ERROR if is_error)
```

The OTLP/JSON payload is hand-built to spec: `traceId`/`spanId` are lowercase
hex strings, `int64` values (timestamps, int attributes) are strings, span kind
is `INTERNAL`, and a tool error sets the span status to `ERROR`. With `--push`, the runner sends it to
Jaeger's OTLP HTTP receiver at `http://localhost:4318/v1/traces`.

Trajectories can contain commands, log lines, credentials and other sensitive
information. Inspect the saved files and use an authorized endpoint before
exporting. The default local mode does not contact Jaeger or start Docker.

**Auto-start with `--push`.** The runner ensures Jaeger is up before pushing (`jaeger.py`): if
the local OTLP port is unreachable it starts the Docker daemon (macOS, via Docker
Desktop), runs the all-in-one container, waits for the receiver, then pushes. So
normally you do nothing — just open the UI at <http://localhost:16686> afterwards
and filter by service `opsharness`. Disable with `--no-auto-start-jaeger`.

If auto-start can't finish (no Docker, port conflict, non-macOS daemon, remote
endpoint), it falls back to writing OTLP/JSON under `output/<session-id>/otel/`
and prints a hint. Start Jaeger yourself with:

```bash
docker run --rm -d --name jaeger -p 127.0.0.1:16686:16686 -p 127.0.0.1:4318:4318 \
  jaegertracing/all-in-one:latest
```

then re-run with `--push`.

## Files

| File | Responsibility |
|------|----------------|
| `agents.py` | Backend registry + `auto` detection (Claude vs Codex by newest session) |
| `claude_backend.py` | Claude backend façade (re-exports `session_locator` + `extract`) |
| `session_locator.py` | Claude: encode cwd → project dir; find current/given session |
| `extract.py` | Claude: parse JSONL, segment blocks, build trajectory dicts |
| `codex_backend.py` | Codex: locate `~/.codex/sessions` rollout, parse, build same trajectory |
| `markdown_report.py` | Render a trajectory into a bilingual Markdown report (agent-agnostic) |
| `otel_export.py` | Trajectory → OTLP/JSON spans; push to Jaeger (file-fallback) |
| `jaeger.py` | Ensure Jaeger is up: check → auto-start daemon + container → wait |
| `run.py` | CLI orchestrator: `--agent` → resolve → extract → write → export |
