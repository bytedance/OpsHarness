# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Build **evaluated trajectories** = trajectory + a sidecar ``label.json``.

A raw trajectory (from observability) carries no feedback. ``/ops-harness:evaluate``
turns it into an *evaluated* trajectory by attaching a ``label.json`` that records:

* **ground_truth** — the actual answer for the task, as a unified ``root_causes`` list
  (the standardized shape: each root is ``{root cause occurrence datetime, root cause
  component, root cause reason}`` with an optional ``time_tolerance_minutes``; a ``None``
  field means that axis is not scored). The evaluate *agent* extracts it by semantically
  reading the ground-truth source — this module never parses that source.
* **score** — the **standardized field-point score** of (parsed prediction vs truth),
  computed by the vendored ``standard_eval`` core (identical to the TestOpsHarness
  framework): ``Score = MatchedPoints / TotalPoints``, with Top-1/3/5 prefix scoring and
  bitmask-DP multi-fault assignment. A ``score_merged`` variant applies the network-reason
  family merge. ``verdict.final_correct`` defaults to **full correctness**
  across the ranked answers. The gate uses Top-1 independently of mining overrides.
* **cost** — tokens / time / rounds / tool-errors from the trajectory ``stats``.

The label.json is what ``/ops-harness:evolve`` consumes. Division of labour: the agent
does the *semantic* part (read truth, match, extract); this module does the *objective*
part (parse, score via the shared ruler, persist).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

from evolve import score
from evolve.standard_eval import evaluation as E

SCHEMA_VERSION = "2.0"
_COST_REF_TOKENS = 200_000  # cost_score reference; 1.0 == this many total tokens

_DT_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?")
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4}")
_CLOCK_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


# --------------------------------------------------------------------------- #
# Trajectory helpers
# --------------------------------------------------------------------------- #
def load_trajectory(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def report_text(traj: dict) -> str:
    text = traj.get("final_text") or ""
    if "{" not in text:  # the standardized answer is a JSON object; fall back to events
        text = "\n".join(e.get("text", "") for e in traj.get("events", [])
                         if e.get("kind") == "text") or text
    return text


def cost_of(traj: dict) -> dict:
    st = traj.get("stats", {}) or {}
    it = st.get("input_tokens") or 0
    ot = st.get("output_tokens") or 0
    n_rounds = sum(1 for e in traj.get("events", [])
                   if e.get("kind") in ("tool_call", "text"))
    return {
        "input_tokens": it, "output_tokens": ot, "total_tokens": it + ot,
        "duration_ms": traj.get("duration_ms") or 0,
        "n_tool_calls": st.get("n_tool_calls") or 0,
        "n_tool_errors": st.get("n_tool_errors") or 0,
        "n_rounds": n_rounds,
    }


def cost_score(cost: dict, ref_tokens: int = _COST_REF_TOKENS) -> float:
    """Normalized cost (lower = cheaper); 1.0 ≈ ``ref_tokens`` total tokens."""
    return round((cost.get("total_tokens") or 0) / float(ref_tokens), 3)


def _extract_window(text: str) -> tuple[str | None, str | None]:
    """Pull a clean (start, end) from free text — robust to verbose phrasings."""
    if not text:
        return None, None
    dts = _DT_RE.findall(text)
    if len(dts) >= 2:
        return dts[0], dts[1]
    date_m = _DATE_RE.search(text)
    times = _CLOCK_RE.findall(text)
    if date_m and len(times) >= 2:
        d = date_m.group(0)
        return f"{d} {times[0]}", f"{d} {times[1]}"
    if len(dts) == 1 and times:
        d = re.split(r"[ T]", dts[0])[0]
        return dts[0], f"{d} {times[-1]}"
    return None, None


def original_task(raw: str) -> str:
    """Remove the invocation wrapper and the harness-supplied answer schema."""
    argument = re.sub(r"^(?:\$diagnose|/ops-harness:diagnose)\s+", "", raw.strip())
    if argument.startswith('"'):
        try:
            decoded = json.loads(argument)
            if isinstance(decoded, str):
                argument = decoded
        except ValueError:
            pass
    return argument.partition("\nOpsHarness dataset binding:")[0].strip()


def task_window(traj: dict) -> tuple[str | None, str | None]:
    """The diagnosed window — from the command args (the task it was given)."""
    s, e = _extract_window(original_task(traj.get("command_args") or ""))
    return (s, e)


# Include offsets in each match so +08:00 cannot become a second clock.
_INCIDENT_TIME = re.compile(
    rf"(?:(?P<day>{_DATE_RE.pattern})[ T])?"
    r"(?<![\d:])(?P<clock>\d{1,2}:\d{2}(?::\d{2})?)(?:[.,](?P<fraction>\d+))?"
    r"(?: ?(?P<zone>UTC ?[+-](?!\d{4}[-/]\d)\d+(?::\d+)*"
    r"|[+-]\d{2}:?\d{2}(?![:\d]|[-/]\d)|(?:Z|UTC)(?![A-Za-z0-9_])))?"
)
_RANGE_SEPARATOR = re.compile(r" to | ?[-–] ?")
# The English dates accepted by _DATE_RE should not depend on LC_TIME.
_MONTHS = {
    name: i
    for i, month in enumerate(
        "January February March April May June July August "
        "September October November December".split(), 1
    )
    for name in (month, month[:3])
}


def _incident_stamp(match, shared_day: str, default_zone: str = "") -> tuple[datetime, str]:
    day = match["day"] or shared_day
    if day[0].isdigit():
        year, month, number = re.split(r"[-/]", day)
    else:
        name, number, year = day.replace(",", "").split()
        month = _MONTHS.get(name.rstrip("."), 0)
    hour, rest = match["clock"].split(":", 1)
    zone = match["zone"] or default_zone
    tail = match.string[match.end():]
    # Do not accept a dangling offset sign as UTC or consume a date separator.
    if zone == "UTC" and re.match(r"[+-](?! ?\d{4}[-/]\d)(?=$|[\s.,;!?])", tail):
        raise ValueError("incomplete UTC offset")
    if zone and re.match(r"[.,]\d", tail):
        raise ValueError("fractional offset")
    zone = "Z" if zone == "UTC" else zone.removeprefix("UTC").strip()
    if zone.startswith(("+", "-")):
        # Validate the whole offset. fromisoformat would carry excess minutes.
        if not re.fullmatch(r"[+-](?:\d{1,2}(?::[0-5]\d)?|\d{2}[0-5]\d)", zone):
            raise ValueError("invalid UTC offset")
        zone = zone.zfill(6 if ":" in zone else 3)  # UTC+5:30 and UTC+8
    stamp = f"{year}-{month:0>2}-{number:0>2}T{hour:0>2}:{rest}{zone}"
    # Keep digits beyond datetime's microsecond precision.
    return datetime.fromisoformat(stamp), (match["fraction"] or "").rstrip("0")


def _incident_key(when: datetime, fraction: str) -> str:
    aware = when.tzinfo is not None
    if aware:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    precision = "seconds" if when.second or fraction else "minutes"
    base = when.isoformat(" ", timespec=precision)
    return base + ("." + fraction if fraction else "") + ("Z" if aware else "")


def incident_window(task: str) -> tuple[str, str] | None:
    """Compare exact endpoints without changing stored labels or assuming a local zone."""
    # Strip the dataset binding before folding whitespace, as in mining.
    text = " ".join(original_task(task).split()).replace("\N{MINUS SIGN}", "-")
    date = _DATE_RE.search(text)
    clocks = list(_INCIDENT_TIME.finditer(text))
    if not date or not clocks:
        return None
    dated = [c for c in clocks if c["day"]]
    share_utc = False
    if len(dated) >= 2:
        # Prefer two explicit dates over incidental clocks in the question.
        clocks = dated
    elif clocks[0]["day"]:
        # In "10:00-10:30 UTC" the dash looks like an offset sign. Only split
        # a complete start timestamp from an end clock with its own UTC marker.
        for sep in _RANGE_SEPARATOR.finditer(text, clocks[0].end("clock")):
            left = _INCIDENT_TIME.fullmatch(text, clocks[0].start(), sep.start())
            if not left:
                break
            right = _INCIDENT_TIME.match(text, sep.end())
            if right and not right["day"] and right[0].endswith(" UTC"):
                clocks = [left, right]
                share_utc = True
                break
    if len(clocks) < 2:
        return None
    first, last = clocks[:2]
    day = dated[0]["day"] if dated else date[0]
    one_date = first["day"] is not None and last["day"] is None
    try:
        a = _incident_stamp(first, day, "UTC" if share_utc else "")
        b = _incident_stamp(last, day)
        if one_date and a[0].tzinfo == b[0].tzinfo and b < a:
            b = b[0] + timedelta(days=1), b[1]
        start, end = _incident_key(*a), _incident_key(*b)
    except (ValueError, OverflowError):
        if any(c["zone"] or c["fraction"] for c in (first, last)):
            return None  # The label display would discard this information.
        start, end = _extract_window(text)
    return (start, end) if start and end and start != end else None


# --------------------------------------------------------------------------- #
# Labeling
# --------------------------------------------------------------------------- #
def label_path_for(traj_path: str | Path) -> Path:
    p = Path(traj_path)
    return p.with_name(p.stem + ".label.json")


def _verdict(sc: dict, sc_merged: dict, correct: str | bool | None,
             notes: str | None) -> dict:
    """Compact verdict over the standard per-case score.

    ``final_correct`` (the positive/negative split for evolve mining) defaults to the
    **full** ``Correct`` (``Score == 1.0`` over the top-5 candidates) — "the diagnosis
    found the whole truth". This is the framework's ``Accuracy`` and, unlike ``Top1Correct``,
    it credits a perfect multi-fault answer (whose faults necessarily span ranks 1..k). The
    headline **gate** metric is separately Top-1 accuracy (ranking quality); both, plus the
    per-rank flags, are kept so the evolver sees the full picture.
    """
    if isinstance(correct, str):
        correct = {"yes": True, "true": True, "no": False, "false": False}.get(
            correct.strip().lower())
    auto = bool(sc.get("Correct"))
    return {
        "final_correct": correct if isinstance(correct, bool) else auto,
        "auto_correct": auto,
        "status": sc.get("status"),
        "score": sc.get("Score"),
        "correct": sc.get("Correct"),
        "partial": sc.get("Partial"),
        "top1_correct": sc.get("Top1Correct"),
        "top3_correct": sc.get("Top3Correct"),
        "top5_correct": sc.get("Top5Correct"),
        "score_merged": sc_merged.get("Score"),
        "top1_correct_merged": sc_merged.get("Top1Correct"),
        "evaluation_reason": sc.get("EvaluationReason"),
        "notes": notes,
    }


def _full_truth_block(full_truth) -> dict | None:
    """Normalize the COMPLETE incident root cause (all elements from the record, even
    fields the query did not grade) into a ``root_causes`` list for richer evolve mining.

    ``full_truth`` may be a flat ``{component, reason, rc_time, provenance}`` (the OpenRCA
    ``openrca_full_truth.json`` shape, built from ``record.csv``) or already a
    ``root_causes`` list. None / empty → no block.
    """
    if not full_truth:
        return None
    roots = score.normalize_truth(full_truth)
    if not roots:
        return None
    prov = full_truth.get("provenance") if isinstance(full_truth, dict) else None
    return {"root_causes": roots, "provenance": prov}


def build_label(traj: dict, truth, *, dataset: str | None = None,
                time_tolerance_minutes: int = 1, full_truth=None,
                traj_file: str | None = None,
                gt_source: str | None = None, match_note: str | None = None,
                correct: str | bool | None = None, notes: str | None = None) -> dict:
    """Assemble the label.json for one trajectory.

    ``truth`` = agent-supplied unified ``root_causes`` (list) or a flat single-fault
    ``{component, reason, rc_time}`` dict (None → cost-only / unscored) — this is the
    **scored** (query-aware) truth. ``full_truth`` = the **complete** incident root cause
    (all elements from the record), stored separately as ``full_ground_truth`` for evolve
    to mine even on fields the query did not grade; it never changes the verdict.
    ``correct`` overrides the deterministic verdict's ``final_correct`` (``yes``/``no``/auto).
    """
    text = report_text(traj)
    pred = score.parse_prediction(text, dataset)
    gt_roots = score.normalize_truth(truth)
    sc = score.score_prediction(pred["root_causes"], gt_roots, dataset,
                                time_tolerance_minutes=time_tolerance_minutes)
    sc_merged = score.score_prediction(pred["root_causes"], gt_roots, dataset,
                                       time_tolerance_minutes=time_tolerance_minutes,
                                       merge=True)
    family, subset = score.family_for(dataset)
    start, end = task_window(traj)
    cost = cost_of(traj)
    return {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": traj.get("trajectory_id"),
        "time_tolerance_minutes": time_tolerance_minutes,
        "trajectory_file": traj_file,
        "session_id": traj.get("session_id"),
        "skill": traj.get("skill"),
        "dataset": dataset, "family": family, "subset": subset,
        "task": {"command_args": traj.get("command_args"), "time_range": [start, end]},
        "ground_truth": {
            "root_causes": gt_roots,
            "source": gt_source,
            "match_note": match_note,
        },
        "full_ground_truth": _full_truth_block(full_truth),
        "prediction": {k: pred.get(k) for k in
                       ("root_causes", "component", "reason", "rc_time",
                        "candidates", "parsed")},
        "score": sc,
        "score_merged": sc_merged,
        "verdict": _verdict(sc, sc_merged, correct, notes),
        "cost": cost,
        "cost_score": cost_score(cost),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_label(traj_path: str | Path, label: dict) -> Path:
    out = label_path_for(traj_path)
    out.write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_label(traj_path: str | Path) -> dict | None:
    p = label_path_for(traj_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- #
# Batch roll-up (the comparable feedback evolve / the verifier gate use)
# --------------------------------------------------------------------------- #
def _case_rows(labels: list[dict], merge: bool) -> list[dict]:
    """Reconstruct the per-case score rows (with cost) the standard summarizer expects."""
    key = "score_merged" if merge else "score"
    rows = []
    for l in labels:
        sc = l.get(key) or l.get("score")
        if not sc:
            continue
        row = dict(sc)
        cost = l.get("cost") or {}
        dur = cost.get("duration_ms")
        row["elapsed_seconds"] = round(dur / 1000.0, 2) if dur else None
        row["tokens"] = cost.get("total_tokens") or None
        rows.append(row)
    return rows


def _mean(labels: list[dict], path: tuple[str, ...]) -> float | None:
    vals = []
    for l in labels:
        v = l
        for k in path:
            v = (v or {}).get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(v)
    return round(sum(vals) / len(vals), 1) if vals else None


def aggregate(labels: list[dict], *, merge: bool = False) -> dict:
    """Roll labels up into the **standard** summary (Acc@1/3/5, PAcc@1/3/5, AvgS@1/3/5,
    Avg Tokens / Avg Elapsed Seconds) via ``standard_eval.summarize_scores`` — identical
    to the framework — plus the evolve-specific cost means. The flat ``top1_accuracy`` /
    cost keys are what the gates compare. ``avg_score`` is descriptive only.
    """
    rows = _case_rows(labels, merge)
    summary = E.summarize_scores(rows) if rows else []
    overall = summary[0] if summary else {}
    scored = [r for r in rows if r.get("status") != "invalid_gt"]
    n_scored = len(scored)
    # The standard summary rounds Avg Tokens for display. Keep the gate input
    # unrounded when every scored case has a measured integer cost.
    if scored and all(type(r["tokens"]) is int and r["tokens"] > 0 for r in scored):
        mean_tokens = overall["Tokens"] / n_scored
    else:
        mean_tokens = overall.get("Avg Tokens") or _mean(labels, ("cost", "total_tokens"))
    return {
        "n_labels": len(labels),
        "n_scored": n_scored,
        "n_correct": overall.get("Correct"),     # full Correct (== final_correct split)
        # headline accuracy = Top-1 (the agent's #1 answer); full Accuracy also surfaced
        "top1_accuracy": overall.get("Top1 Accuracy"),
        "top3_accuracy": overall.get("Top3 Accuracy"),
        "top5_accuracy": overall.get("Top5 Accuracy"),
        "accuracy": overall.get("Accuracy"),
        "partial_accuracy": overall.get("Partial Accuracy"),
        "avg_score": overall.get("Avg Score"),
        "top1_avg_score": overall.get("Top1 Avg Score"),
        "top1_partial_accuracy": overall.get("Top1 Partial Accuracy"),
        "mean_total_tokens": mean_tokens,
        "mean_duration_ms": _mean(labels, ("cost", "duration_ms")),
        "mean_tool_calls": _mean(labels, ("cost", "n_tool_calls")),
        "mean_cost_score": _mean(labels, ("cost_score",)),
        "summary": summary,
    }


def token_total(batch: dict) -> int | None:
    """Read the replay total or the standard scorer's overall total."""
    total = batch.get("total_tokens")
    summary = batch.get("summary")
    if total is None and isinstance(summary, list) and summary and isinstance(summary[0], dict):
        row = summary[0]
        if row.get("Group") == "overall" and row.get("Total") == batch.get("n_scored"):
            total = row.get("Tokens")
    return total if type(total) is int and total >= 0 else None


def _measured_token_mean(batch: dict) -> Fraction | None:
    """Require an exact round trip to the supplied mean."""
    n = batch.get("n_cases", batch.get("n_scored"))
    if type(n) is not int or n <= 0:
        return None
    mean = batch["mean_total_tokens"]
    total = token_total(batch)
    if total is None:
        # Public verdicts retain only the count and means. If a single token
        # exceeds the float spacing, at most one integer can give this mean.
        if math.ulp(mean) >= 1 / n:
            return None
        total = math.floor(Fraction(mean) * n)
        if total / n != mean:
            total += 1
    try:
        return Fraction(total, n) if total / n == mean else None
    except OverflowError:
        return None


def compare_batches(before: dict, after: dict) -> dict:
    """Apply the manuscript's two predicates to aligned batch measurements.

    Both gates require non-decreasing Top-1 accuracy and a mean-token increase no
    greater than max(5% of baseline tokens, 1). The source gate additionally
    requires an accuracy gain or token reduction; the Outer Gate does not require
    strict improvement. Avg Score and duration are descriptive, not acceptance
    criteria. Missing/invalid required measurements raise instead of passing.

    Compare the exact ratios of token totals to case counts when both are
    available. Otherwise compare the supplied decimal means without inferring
    missing precision. Report the original measurements and float deltas.

    Callers must establish identical cohort membership and complete measurements
    before comparing aggregates. This function does not inspect case identities.
    """
    for name, batch in (("before", before), ("after", after)):
        if not isinstance(batch, dict):
            raise ValueError(f"{name} must be an aggregate object")
        for key in ("top1_accuracy", "mean_total_tokens"):
            value = batch.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name}.{key} must be a finite nonnegative number")
            if key == "top1_accuracy" and value > 1:
                raise ValueError(f"{name}.top1_accuracy must be in [0, 1]")

    def d(key, lower_better=False):
        b, a = before.get(key), after.get(key)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in (b, a)):
            return None
        # Never round before deciding acceptance: even a small regression fails.
        delta = a - b
        return {"before": b, "after": a, "delta": delta,
                "improved": (delta < 0) if lower_better else (delta > 0)}

    acc = d("top1_accuracy")
    avg = d("avg_score")
    full = d("accuracy")
    tok = d("mean_total_tokens", lower_better=True)
    dur = d("mean_duration_ms", lower_better=True)

    acc_ok = acc["delta"] >= 0
    # Both sides must use the same representation. Keep the displayed deltas.
    baseline, candidate = _measured_token_mean(before), _measured_token_mean(after)
    if baseline is None or candidate is None:
        baseline, candidate = Fraction(str(tok["before"])), Fraction(str(tok["after"]))
    cost_ok = candidate - baseline <= max(baseline / 20, 1)
    tok["improved"] = candidate < baseline
    strictly = bool(acc_ok and cost_ok and (acc["delta"] > 0 or tok["improved"]))
    return {
        "top1_accuracy": acc, "avg_score": avg, "accuracy": full,
        "tokens": tok, "duration": dur,
        "accuracy_not_regressed": acc_ok, "cost_not_increased": cost_ok,
        "non_regression": bool(acc_ok and cost_ok),
        "strictly_better": strictly,
        "pass": strictly,
    }
