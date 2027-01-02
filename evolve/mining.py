# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Source-only trajectory triage for the evolver. Hints, never gate decisions."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from evolve import evaluate as ev
from evolve import patterns, score
from evolve.standard_eval import evaluation as E

FIELDS = {E.FIELD_COMPONENT: "component", E.FIELD_REASON: "reason", E.FIELD_TIME: "time"}
# Search executable requests, not command output, menu descriptions or model reasoning.
# A lexical hit is a pointer to inspect, not proof that the calculation was decisive.
MOVES = {
    "groupby": r"\bgroupby\s*\(|\bgroup\s+by\b",
    "quantile": r"\b(?:nan)?(?:quantile|percentile)\s*\(",
    "alignment": r"\b(?:resample|merge_asof|to_datetime|fromtimestamp|tz_convert)\s*\(",
    "difference": r"\b(?:diff|pct_change|gradient|shift)\s*\(",
    "join": r"\b(?:merge|join)\s*\(|\b(?:left|inner)\s+join\b",
    "baseline": r"\b(?:median|nanmedian|rolling|mad)\s*\(",
    "tail": r"\b(?:nlargest|nsmallest|argsort|sort_values)\s*\(",
    "trace": r"\b(?:parent_span_id|parentspanid|spanid|trace_id|traceid|span_id)\b",
    "bounded_read": r"\b(?:chunksize|usecols)\s*=|\b(?:scan_csv|scan_parquet)\s*\(",
}
CODE = re.compile(r"\b(?:python(?:3(?:\.\d+)?)?|awk|duckdb|sqlite3|select|polars|pandas)\b", re.I)
HEADING = re.compile(r"^# ([a-z][a-z_0-9-]+) [—-] ", re.M)
FAIL = re.compile(
    r"Traceback \(most recent call last\)|Process exited with code [1-9]|can't create temp file for here.document"
)


def failed_call(event, output):
    return bool(
        event.get("is_error") or event.get("exit_code") not in (None, 0) or FAIL.search(output)
    )


ERROR_CLASS = re.compile(
    r"^(?:\w+\.)*(MergeError|KeyError|TypeError|ValueError|IndexError|AttributeError|ParserError):",
    re.M,
)


def recurring_retries(rows, incidents):
    """Repeated error and next comparable operation. These are pointers, never votes."""
    by_issue = defaultdict(dict)
    for row in rows:
        name = row["id"]
        group = incidents[name]
        if group is None or row["route"] == "invalid_output":
            continue
        for step in row["steps"]:
            for attempt in step.get("possible_retries", ()):
                key = (attempt["exception"], tuple(step["streams"]), tuple(attempt["operations"]))
                by_issue[key].setdefault(group, [name, attempt["event"], step["event"]])
    return [
        dict(exception=err, streams=list(streams), operations=list(ops), refs=list(refs.values()))
        for (err, streams, ops), refs in sorted(by_issue.items())
        if len(refs) >= 2
    ]


def trace_steps(traj, *, track_failures=False):
    """Index public tool interactions. Never send raw logs or truth into an edit."""
    steps = []
    inputs, scripts = {}, {}
    pending = []
    awaiting_output = defaultdict(list)
    for i, event in enumerate(traj.get("events", []), 1):
        if event.get("kind") != "tool_call" or event.get("is_sidechain"):
            continue
        cmd = event.get("input") or ""
        if isinstance(cmd, dict):
            cmd = next((cmd[k] for k in ("command", "cmd", "code", "file_path") if cmd.get(k)), "")
        if not isinstance(cmd, str):
            cmd = json.dumps(cmd)
        output = str(event.get("output") or "")
        error = failed_call(event, output)
        cards = []
        moves = []
        if not error and output:
            if "tools/" in cmd and ".md" in cmd:
                cards = sorted(set(HEADING.findall(output)))
            if CODE.search(cmd):
                moves = [name for name, pat in MOVES.items() if re.search(pat, cmd, re.I)]
        ops, reads, script, streams, parsed = (
            patterns.inspect(cmd, inputs, scripts)
            if not error and output
            else ([], [], None, [], False)
        )
        if (
            parsed
            and "join" in moves
            and not {"join", "merge"}.intersection(ops)
            and not re.search(r"\b(?:left|inner)\s+join\b", cmd, re.I)
        ):
            moves.remove("join")
        failed_read = {}
        if error and (failure := ERROR_CLASS.search(output)):
            attempted, paths, _, channels, _ = patterns.inspect(cmd, inputs, {})
            if track_failures and paths and channels:
                hint = dict(
                    streams=channels,
                    exception=failure[1],
                    empty_concat=failure[1] == "ValueError"
                    and output[failure.end() :].partition("\n")[0].strip()
                    == "No objects to concatenate",
                    next_output=None,
                )
                failed_read["failed_read"] = hint
                awaiting_output[tuple(paths)].append(hint)
            verbs = set(attempted) & patterns.MEASURE
            if failure[1] == "MergeError":
                verbs &= {"merge", "merge_asof", "join"}
            if paths and verbs:
                pending.append((event.get("index", i), failure[1], paths, verbs))
        steps.append(
            {
                "event": event.get("index", i),
                "error": error,
                "chars": len(output),
                "moves": moves,
                "operations": ops,
                "reads": reads,
                "streams": streams,
                "script": script,
                "cards": cards,
                **failed_read,
            }
        )
        if reads and awaiting_output:
            for hint in awaiting_output.pop(tuple(reads), []):
                hint["next_output"] = steps[-1]["event"]
        if reads and pending:
            for attempt in pending[:]:
                index, exc, paths, verbs = attempt
                overlap = sorted(verbs.intersection(ops))
                if exc == "MergeError" and "merge" in overlap:
                    overlap = ["merge"]
                if reads == paths and overlap:
                    steps[-1].setdefault("possible_retries", []).append(
                        dict(event=index, exception=exc, operations=overlap)
                    )
                    pending.remove(attempt)
    return steps


def reuse_groups(steps):
    groups = defaultdict(list)
    for step in steps:
        for key in step["reads"]:
            groups[key].append(step)
    result = []
    for hits in groups.values():
        if len(hits) < 2:
            continue
        scripts = defaultdict(list)
        for step in hits:
            scripts[step["script"]].append(step["event"])
        result.append(
            dict(
                events=[s["event"] for s in hits],
                same_code=[v for v in scripts.values() if len(v) > 1],
            )
        )
    return result


def classify(label):
    """Separate answer completeness, ranking and predicate coverage under the original ruler."""
    gt = label["ground_truth"]["root_causes"]
    pred = label["prediction"]["root_causes"][:5]
    ds = label["dataset"]
    tol = label.get("time_tolerance_minutes", 1)
    if not gt or label["score"].get("status") == "invalid_gt":
        raise ValueError("unscored source")
    depth = next(
        (
            k
            for k in range(1, len(pred) + 1)
            if score.score_prediction(pred[:k], gt, ds, time_tolerance_minutes=tol)["Correct"]
        ),
        None,
    )

    def hits(root, p):
        return {
            FIELDS[f]: hit
            for f, hit in E.pair_score(root, p, default_time_tolerance_minutes=tol)[
                "field_hits"
            ].items()
        }

    first = {}
    missing = []
    hidden = []
    if len(gt) == 1:
        first = hits(gt[0], pred[0] if pred else {})
        covered = [hits(gt[0], p) for p in pred]
        missing = sorted(f for f in first if not any(h.get(f) for h in covered))
        full = (label.get("full_ground_truth") or {}).get("root_causes", [])
        if len(full) == 1:
            hidden = sorted(
                f
                for f, ok in hits(full[0], pred[0] if pred else {}).items()
                if not ok and f not in first
            )
    if not label["prediction"].get("parsed"):
        route = "invalid_output"
    elif len(gt) > 1:
        route = "multi"
    elif label["score"]["Top1Correct"]:
        route = "top1"
    elif label["score"]["Correct"]:
        route = "ranking"
    else:
        route = "recall" if missing else "binding"
    diagnosis = dict(
        route=route, depth=depth, first_fields=first, missing=missing, full_only_misses=hidden
    )
    if route == "recall":
        unanswered = sorted(
            name
            for field, name in FIELDS.items()
            if name in missing and not any(E.has_value(p.get(field)) for p in pred)
        )
        if unanswered:
            diagnosis["unanswered"] = unanswered
    if len(gt) > 1:
        roots = []
        for root in gt:
            checks = [hits(root, p) for p in pred]
            ranks = [i for i, fields in enumerate(checks, 1) if fields and all(fields.values())]
            absent = sorted(k for k in hits(root, {}) if not any(x.get(k) for x in checks))
            roots.append(dict(ranks=ranks, missing=absent))
        if route == "invalid_output":
            state = route
        elif depth is not None:
            state = "complete" if depth <= len(gt) else "ranking"
        elif any(item["missing"] for item in roots):
            state = "recall"
        elif any(not item["ranks"] for item in roots):
            state = "binding"
        else:
            # Every incident has a full match, but no one-to-one assignment covers all.
            state = "collision"
        diagnosis["multi"] = dict(n=len(gt), state=state, depth=depth, roots=roots)
    return diagnosis


def localization(traj, label, info, steps):
    """Successful telemetry output mentioning a missed target, without exporting its name."""
    if info["first_fields"].get("component") is not False or info["route"] == "invalid_output":
        return {}
    root = label["ground_truth"]["root_causes"][0]
    names = E.component_set(root.get(E.FIELD_COMPONENT))
    if not names:
        return {}
    ranks = label["prediction"]["root_causes"][:5]
    depth = next(
        (i for i, p in enumerate(ranks, 1) if E.component_set(p.get(E.FIELD_COMPONENT)) & names),
        None,
    )
    literals = "|".join(re.escape(k) for k in sorted(names))
    pattern = re.compile(r"(?<![\w-])(?:" + literals + r")(?:-grpc)?(?:-\d+)?(?=$|[^\w-]|_)", re.I)
    visible = defaultdict(list)
    calls = [
        e
        for e in traj.get("events", [])
        if e.get("kind") == "tool_call" and not e.get("is_sidechain")
    ]
    for call, step in zip(calls, steps, strict=True):
        if (
            step["error"]
            or not step["streams"]
            or not pattern.search(str(call.get("output") or ""))
        ):
            continue
        for stream in step["streams"]:
            visible[stream].append(step["event"])
    return dict(localization=dict(first_rank=depth, events=dict(visible)))


def _trace_review(row):
    """Point to public commands to inspect, without inferring execution or root cause."""
    steps = [s for s in row["steps"] if not s["error"]]
    reads = [s for s in steps if "traces" in s["streams"]]
    if not reads:
        return None
    links = [s["event"] for s in reads if {"trace", "join"} <= set(s["moves"])]
    mentions = row["localization"]["events"].get("traces", [])
    if mentions:
        check = "audit_pairs" if links else "pair_endpoints"
    else:
        check = "follow_children" if links else "check_coverage"
    return dict(
        check=check,
        reads=[s["event"] for s in reads],
        link_hints=links,
        mentions=mentions,
        card_events=[
            s["event"]
            for s in steps
            if {"boundary_wait", "endpoint_contrast"}.intersection(s["cards"])
        ],
    )


def repeated_localization(rows, groups, truths):
    """Find repeated, isolated location misses for a graded component and mechanism."""
    matches = defaultdict(lambda: defaultdict(list))
    reviews = {}
    controls = defaultdict(dict)
    for row in rows:
        key = row["id"]
        hits = row["first_fields"]
        if (
            groups[key] is not None
            and row["route"] == "top1"
            and hits.get("component")
            and hits.get("reason")
            and not row.get("full_only_misses")
            and any(not s["error"] and "traces" in s["streams"] for s in row["steps"])
        ):
            reason = E.normalized_text(truths[key][0].get(E.FIELD_REASON))
            controls[reason].setdefault(groups[key], key)
        if (
            groups[key] is None
            or "localization" not in row
            or not hits.get("reason")
            or any(not v for k, v in hits.items() if k != "component")
        ):
            continue
        root = truths[key][0]
        target = tuple(sorted(E.component_set(root.get(E.FIELD_COMPONENT))))
        reason = E.normalized_text(root.get(E.FIELD_REASON))
        if target and reason:
            matches[target, reason][groups[key]].append(key)
            if details := _trace_review(row):
                reviews[key] = details
    result = []
    for (_, reason), by_case in matches.items():
        if len(by_case) < 2:
            continue
        pattern = dict(incidents=len(by_case), refs=list(by_case.values()))
        details = {k: reviews[k] for refs in by_case.values() for k in refs if k in reviews}
        if details:
            pattern["trace_review"] = details
            pattern["trace_controls"] = [
                name for group, name in controls[reason].items() if group not in by_case
            ]
        result.append(pattern)
    return result


def _source(dataset, path):
    path = Path(path)
    label = ev.load_label(path)
    if not label or label.get("dataset") != dataset:
        raise ValueError(f"expected labeled source diagnosis for {dataset}: {path.name}")
    traj = ev.load_trajectory(path)
    name = traj.get("trajectory_id")
    if (
        traj.get("skill") != "diagnose"
        or not name
        or not traj.get("command_args")
        or label.get("trajectory_id") != name
        or label.get("session_id") != traj.get("session_id")
        or label.get("task", {}).get("command_args") != traj["command_args"]
        or label["prediction"]["root_causes"]
        != score.parse_prediction(ev.report_text(traj), dataset)["root_causes"]
    ):
        raise ValueError("source identity or prediction differs from label")
    steps = trace_steps(traj, track_failures=True)
    task = " ".join(ev.original_task(traj["command_args"]).split())
    group = traj.get("incident_id") or None
    row = dict(
        id=name,
        split="D+" if label["verdict"]["final_correct"] else "D-",
        tokens=label["cost"].get("total_tokens") or None,
        steps=steps,
        repeated_inputs=reuse_groups(steps),
        **classify(label),
    )
    row.update(localization(traj, label, row, steps))
    reasons = ranked_reasons(label["prediction"]["root_causes"])
    return row, task, group, reasons, label["ground_truth"]["root_causes"]


def _incident_groups(tasks, hints):
    """Unify original ids, replay windows and repeated questions before counting evidence."""
    parent = {name: name for name in tasks}

    def find(name):
        while name != parent[name]:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    owners = {}
    for name, task in tasks.items():
        keys = [("task", task.casefold())]
        if hints[name] is not None:
            keys.append(("incident", hints[name]))
        if window := ev.incident_window(task):
            keys.append(("window", window))
        for key in keys:
            other = owners.setdefault(key, name)
            parent[find(name)] = find(other)
    # A repeated question alone cannot establish independent evidence.
    reliable = {find(name) for (kind, _), name in owners.items() if kind in ("incident", "window")}
    return {name: find(name) if find(name) in reliable else None for name in tasks}


def ranked_reasons(roots):
    return [E.normalized_text(r.get(E.FIELD_REASON)) for r in roots[:5]]


def reason_controls(row, controls, reasons, incidents, truths):
    """Find independent controls for a misplaced or missing graded reason."""
    name = row["id"]
    failed = {k for k, v in row["first_fields"].items() if not v}
    if (
        row["route"] not in ("ranking", "recall")
        or failed != {"reason"}
        or not reasons[name]
        or incidents[name] is None
    ):
        return None
    rival = reasons[name][0]
    if row["route"] == "ranking":
        target = reasons[name][row["depth"] - 1]
    elif "reason" in row["missing"] and len(truths[name]) == 1:
        target = E.normalized_text(truths[name][0].get(E.FIELD_REASON))
    else:
        return None
    if not target or not rival or target == rival:
        return None
    seen = {card for step in row["steps"] for card in step["cards"]}
    sides = {"target_first": {}, "rival_first": {}}
    for control in controls:
        key = control["id"]
        group = incidents[key]
        if group is None or group == incidents[name] or not control["first_fields"].get("reason"):
            continue
        winners = reasons[key]
        if winners[0] not in (target, rival):
            continue
        side, opposite = (
            ("target_first", rival) if winners[0] == target else ("rival_first", target)
        )
        depth = winners.index(opposite) + 1 if opposite in winners else None
        cards = {}
        for step in control["steps"]:
            for card in step["cards"]:
                if card not in seen:
                    cards.setdefault(card, step["event"])
        candidate = dict(id=key, opposite_depth=depth, extra_card_events=cards)
        last = sides[side].get(group)
        if last is None or (depth or 6) < (last["opposite_depth"] or 6):
            sides[side][group] = candidate
    ambiguous = sides["target_first"].keys() & sides["rival_first"].keys()
    return {
        side: [item for group, item in by_group.items() if group not in ambiguous]
        for side, by_group in sides.items()
    }


def mine(dataset, paths):
    """Only consume explicit source trajectories. No discovery of B or other sessions."""
    rows = []
    tasks = {}
    incidents = {}
    features = {}
    reasons = {}
    truths = {}
    observations = defaultdict(lambda: defaultdict(dict))
    if not paths:
        raise ValueError("explicit source trajectories required")
    for path in paths:
        row, task, group, ranked, truth = _source(dataset, path)
        name = row["id"]
        if name in tasks:
            raise ValueError("duplicate source trajectory")
        rows.append(row)
        tasks[name] = task
        reasons[name] = ranked
        truths[name] = truth
        incidents[name] = group
    incidents = _incident_groups(tasks, incidents)
    for row in rows:
        name = row["id"]
        group = incidents[name]
        features[name] = set()
        for step in row["steps"]:
            for move in step["moves"]:
                features[name].add(move)
                if group is not None and row["route"] != "invalid_output":
                    observations[move][row["split"]].setdefault(group, [name, step["event"]])
    recurring = []
    for move, by_split in sorted(observations.items()):
        pos, neg = by_split["D+"], by_split["D-"]
        if max(len(pos), len(neg)) >= 2:
            recurring.append(
                dict(
                    move=move,
                    positive_incidents=len(pos),
                    negative_incidents=len(neg),
                    positive_refs=list(pos.values()),
                    negative_refs=list(neg.values()),
                )
            )
    controls = [
        r for r in rows if r["route"] == "top1" and r["split"] == "D+" and not r["full_only_misses"]
    ]
    contrasts = []
    for row in rows:
        name = row["id"]
        if row["route"] in ("top1", "invalid_output", "multi") or not controls:
            continue

        failed = {f for f, ok in row["first_fields"].items() if not ok}

        def proximity(control, name=name, row=row, failed=failed):
            key = control["id"]
            return (
                tasks[key] != tasks[name],
                not incidents[key] or incidents[key] != incidents[name],
                len(failed - control["first_fields"].keys()),
                control["first_fields"].keys() != row["first_fields"].keys(),
                -len(features[key] & features[name]),
                control["tokens"] or float("inf"),
                key,
            )

        control = min(controls, key=proximity)
        best = control["id"]
        contrasts.append(
            dict(
                source=name,
                stream_difference=patterns.stream_difference(control["steps"], row["steps"]),
                first_difference=patterns.first_difference(control["steps"], row["steps"]),
                control=best,
                reason_controls=reason_controls(row, controls, reasons, incidents, truths),
                unverified_by_control=sorted(failed - control["first_fields"].keys()),
                pairing="same_task"
                if tasks[best] == tasks[name]
                else "same_incident"
                if incidents[best] and incidents[best] == incidents[name]
                else "other_incident",
                check_skipped=sorted(features[best] - features[name]),
                check_extra=sorted(features[name] - features[best]),
            )
        )
    return dict(
        dataset=dataset,
        routes=dict(Counter(r["route"] for r in rows)),
        sources=rows,
        recurring=recurring,
        recurring_retries=recurring_retries(rows, incidents),
        repeated_localization=repeated_localization(rows, incidents, truths),
        tool_candidates=patterns.candidates(rows, incidents),
        contrasts=contrasts,
    )
