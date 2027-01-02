# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Replay frozen cohorts and authorize promotion from per-diagnosis evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from evaluation.public_verdict import public_verdict
from evolve import brief as source_brief
from evolve import evaluate as ev
from evolve import feedback, measurement, mining, proposals, score, stage


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def _read(path):
    if not path.is_file():
        raise ValueError("missing replay evidence or uninitialized plan")
    return json.loads(path.read_text())


def _plane(root, ds):
    """Pin shared diagnosis instructions, tools, hooks, bindings and answer schema."""
    h = hashlib.sha256()
    for name in (
        "AGENTS.md",
        "CLAUDE.md",
        "evaluation/public_verdict.py",
        "skills",
        "tools",
        "hooks",
        "agents",
        ".codex",
        ".agents",
        f"configs/{ds}",
    ):
        path = root / name
        if name.startswith("configs/"):
            files = [
                f
                for child in path.iterdir()
                if child.name not in {"evolve", "knowledge"}
                for f in (child.rglob("*") if child.is_dir() else [child])
            ]
        else:
            files = list(path.rglob("*")) if path.is_dir() else [path]
        for f in sorted(files):
            if not f.is_file() and not f.is_symlink():
                continue
            if (
                "__pycache__" in f.parts
                or f.name in {".DS_Store", "_active.json"}
                or f.suffix == ".pyc"
            ):
                continue
            h.update(str(f.relative_to(root)).encode() + b"\0")
            h.update(
                hashlib.sha256(
                    os.readlink(f).encode() if f.is_symlink() else f.read_bytes()
                ).digest()
            )
    return h.hexdigest()


def _context(root, sr):
    m = stage._read_manifest(sr)
    ds = m["dataset"]
    if (
        m["status"] not in {"staged", "verifying"}
        or sr != root.resolve() / stage.STAGE_DIRNAME / m["stage_id"]
        or m["source_root"] != str(root.resolve())
        or stage.knowledge_fingerprint(root, ds) != m["base_fingerprint"]
    ):
        raise ValueError("closed, foreign or stale stage")
    active = _read(sr / "tools/_active.json")
    if active.get("dataset_name") != ds:
        raise ValueError("dataset binding changed")
    store = root / "configs" / ds / "evolve" / "verification" / sr.name
    return m, ds, store


def source_manifest(dataset, paths):
    """Recover the source cohort without allowing repeated diagnoses to reweight it."""
    cases = []
    seen = {}
    for path in paths:
        t = ev.load_trajectory(path)
        row = dict(
            case_id=f"s{len(cases):04}",
            trajectory=str(path),
            task=ev.original_task(t.get("command_args") or ""),
            incident_id=t.get("incident_id"),
        )
        data = _case(row, dataset, True)
        row["incident_id"] = data["incident_id"]
        key = " ".join(row["task"].lower().split())
        identity = digest([data["incident_id"], data["truth"], data["tolerance"]])
        if key in seen:
            if identity != seen[key]:
                raise ValueError("same task has conflicting incident or scoring labels")
            continue
        seen[key] = identity
        cases.append(row)
    if not cases:
        raise ValueError("explicit source trajectories required")
    return cases


def _case(row, ds, source):
    case_id = row.get("case_id")
    task = row.get("task")
    if (
        not isinstance(case_id, str)
        or not case_id.strip()
        or not isinstance(task, str)
        or not task.strip()
    ):
        raise ValueError("each case requires an id and a truth-free task")
    window = ev.task_window({"command_args": task})
    key = ev.incident_window(task)
    display = list(window) if key and all(window) and window[0] != window[1] else None
    incident = row.get("incident_id")
    if not incident and key:
        # Retain old implicit IDs only if the display still identifies both endpoints.
        legacy = " ".join(display or ())
        incident = legacy if legacy and ev.incident_window(legacy) == key else " ".join(key)
    if not isinstance(incident, str) or not incident.strip():
        raise ValueError("incident_id required for tasks with no explicit window")
    tol = row.get("time_tolerance_minutes", 1)
    full = None
    if source:
        path = Path(row["trajectory"])
        mining._source(ds, path)
        label = ev.load_label(path)
        if task.strip() != ev.original_task(label["task"]["command_args"]):
            raise ValueError("source task differs from diagnosis")
        gt = label["ground_truth"]["root_causes"]
        tol = label.get("time_tolerance_minutes", 1)
        full = label.get("full_ground_truth")
    else:
        gt = score.normalize_truth(row.get("truth_root_causes") or row.get("truth"))
    if (
        not gt
        or type(tol) is not int
        or tol < 0
        or score.score_prediction([], gt, ds)["status"] == "invalid_gt"
    ):
        raise ValueError("unscored or missing truth")
    return dict(
        case_id=case_id,
        task=task,
        incident_id=incident,
        truth=gt,
        full=full,
        tolerance=tol,
        window=display,
    )


def _bed(root, ds):
    batch = _read(root / "configs" / ds / "evolve/test_batch.json")
    if batch.get("dataset") != ds:
        raise ValueError("verification dataset mismatch")
    rows = [_case(r, ds, False) for r in batch["cases"]]
    floor = max(
        3, int(os.getenv("OPSHARNESS_MIN_TESTBED", "3")), int(batch.get("required_incidents", 0))
    )
    if len({r["incident_id"] for r in rows}) < floor:
        raise ValueError("not enough resolved incidents for verification bed B")
    return rows


def _membership(rows):
    sets = {"id": set(), "incident": set(), "task": set(), "window": set()}
    for r in rows:
        sets["id"].add(r["case_id"])
        sets["incident"].add(r["incident_id"].strip())
        sets["task"].add(" ".join(r["task"].lower().split()))
        # Recompute from the original task. Stored windows can omit offsets.
        if window := ev.incident_window(r["task"]):
            sets["window"].add(window)
    if not rows or len(sets["id"]) != len(rows) or len(sets["task"]) != len(rows):
        raise ValueError("empty cohort or duplicate query")
    return sets


def _check_disjoint(source, bed):
    a, b = _membership(source), _membership(bed)
    if any(a[k] & b[k] for k in a):
        raise ValueError("source and B overlap")


def pipeline_identity(agent):
    """Detect runner and externally selected environment drift between waves."""
    program = os.environ.get("OPSHARNESS_CODEX", "codex") if agent == "codex" else "claude"
    path = Path(shutil.which(program) or program).resolve()
    stamp = None
    if path.is_file():
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
    return digest([str(path), stamp, os.getenv("OPSHARNESS_REPLAY_SYSTEM")])


def _share(store):
    return store.parent.parent / "source_reviews" / store.name


def _source_plan(plan):
    return {key: plan[key] for key in ("source", "control", "base", "settings")}


def initial_observation(source, row, ds):
    """Regrade the original once, pin its identity, and keep no raw events in the plan."""
    if ev.original_task(source["command_args"]) != row["task"].strip():
        raise ValueError("original source out of order")
    label = ev.build_label(
        source, row["truth"], dataset=ds, time_tolerance_minutes=row["tolerance"]
    )
    info = mining.classify(label)
    return dict(
        trajectory=digest(source),
        session=digest(source.get("session_id")),
        route=info["route"],
        first_fields=info["first_fields"],
    )


def prepare(root, sr, sources, agent_cli, model, effort):
    """Verifier freezes a complete, disjoint plan before any stage edit."""
    m, ds, store = _context(root, sr)
    if (
        store.exists()
        or _share(store).exists()
        or m.get("plan")
        or any(m["rounds"].values())
        or stage.knowledge_fingerprint(sr, ds) != m["base_fingerprint"]
    ):
        raise ValueError("need a pristine, unplanned stage")
    if not model or not effort or agent_cli not in ("codex", "claude"):
        raise ValueError("pin model, agent and effort")
    source = []
    for entry in sources:
        row = _case(entry, ds, True)
        row["initial"] = initial_observation(ev.load_trajectory(entry["trajectory"]), row, ds)
        source.append(row)
    bed = _bed(root, ds)
    _check_disjoint(source, bed)
    control = _plane(root, ds)
    if _plane(sr, ds) != control:
        raise ValueError("stage instructions differ from live")
    plan = dict(
        source=source,
        bed=bed,
        control=control,
        base=m["base_fingerprint"],
        settings=dict(
            agent_cli=agent_cli,
            model=model,
            effort=effort,
            dataset=ds,
            pipeline=pipeline_identity(agent_cli),
        ),
    )
    _save(store / "plan.json", plan)
    _save(_share(store) / "plan.json", _source_plan(plan))
    m["source_plan"] = digest(_source_plan(plan))
    m["plan"] = digest(plan)
    stage._write_manifest(sr, m)
    return {"stage_id": sr.name, "source_queries": len(source), "verification_queries": len(bed)}


def _plan(root, sr, *, source_only):
    m, ds, store = _context(root, sr)
    source = _read(_share(store) / "plan.json")
    if digest(source) != m.get("source_plan") or source["base"] != m["base_fingerprint"]:
        raise ValueError("source plan changed")
    plan = source
    if not source_only:
        plan = _read(store / "plan.json")
        if (
            digest(plan) != m.get("plan")
            or _source_plan(plan) != source
            or _bed(root, ds) != plan["bed"]
        ):
            raise ValueError("plan or frozen verification membership changed")
        _check_disjoint(plan["source"], plan["bed"])
    if pipeline_identity(plan["settings"]["agent_cli"]) != plan["settings"].get("pipeline"):
        raise ValueError("runner changed since baseline")
    if _plane(root, ds) != plan["control"] or _plane(sr, ds) != plan["control"]:
        raise ValueError("shared diagnosis instructions changed")
    return m, ds, store, plan


def diagnose(sr, case, folder, settings):
    """Run with only an opaque id and task. All outputs stay outside diagnosis cwd."""
    with TemporaryDirectory(prefix="opsharness-replay-") as tmp:
        clean = Path(tmp).resolve() / "harness"
        clean.mkdir()
        stage.copy_harness(sr, clean, settings["dataset"])
        result = stage._run_one_case(
            clean,
            case,
            folder,
            2400,
            settings["model"],
            settings["agent_cli"],
            [],
            settings["dataset"],
            settings["effort"],
        )
    if result.get("error_kind") == "low_disk":
        raise ValueError("low disk space, resume the same wave after freeing space")
    if result.get("returncode") != 0 or result.get("error") or result.get("is_error"):
        raise ValueError("failed measurement, retry the same wave")
    return _read(folder / "trajectories" / (case["case_id"] + ".json"))


def _wave(sr, store, plan, group, tag, fingerprint, run=False):
    rows = plan[group]
    folder = store / tag / group
    header = {"plan": digest(plan), "fingerprint": fingerprint, "tag": tag, "group": group}
    if run and not (folder / "header.json").exists():
        _save(folder / "header.json", header)
    if _read(folder / "header.json") != header:
        raise ValueError("stale measurement, wrong cohort or candidate")
    labels = []
    settings = plan["settings"]
    for i, row in enumerate(rows):
        opaque = f"q{i:04}"
        path = folder / (opaque + ".measurement.json")
        task = {"case_id": opaque, "task": row["task"]}
        if run and not path.exists():
            t = diagnose(sr, task, folder, settings)
            if measurement.terminal_error(t):
                _save(folder / "incomplete" / f"{opaque}-{uuid4().hex}.json", t)
                raise ValueError(
                    "terminal error instead of a diagnosis, inspect and retry the same wave"
                )
            measurement.checked_usage(t["stats"])
            _save(path, dict(trajectory=t, checksum=digest(t), identity=digest(row), header=header))
        record = _read(path)
        t = record["trajectory"]
        if (
            record.get("checksum") != digest(t)
            or record.get("identity") != digest(row)
            or record.get("header") != header
            or t.get("command_args") != task["task"]
            or t.get("model") != settings["model"]
            or t.get("agent") != settings["agent_cli"]
            or t.get("skill") != "diagnose"
            or not t.get("session_id")
            or digest(t["session_id"]) == row.get("initial", {}).get("session")
            or not t.get("final_text")
            or measurement.terminal_error(t)
        ):
            raise ValueError("invalid measurement identity")
        measurement.checked_usage(t["stats"])
        label = ev.build_label(
            t,
            row["truth"],
            dataset=settings["dataset"],
            full_truth=row["full"],
            time_tolerance_minutes=row["tolerance"],
        )
        if label["score"]["status"] == "invalid_gt":
            raise ValueError("invalid truth")
        if run:
            export = folder / "evaluated" / (opaque + ".json")
            _save(export, t)
            _save(ev.label_path_for(export), label)
        labels.append(label)
    stamp = dict(
        header=header,
        measurements=[
            digest(_read(folder / f"q{i:04}.measurement.json")) for i in range(len(rows))
        ],
    )
    complete = folder / "complete.json"
    if run and not complete.exists():
        _save(complete, stamp)
    if _read(complete) != stamp:
        raise ValueError("completed replay changed")
    return labels


def review(root, sr, sources, *, brief=False):
    """Compare evaluated originals to the pristine source replay. Never read the private bed."""
    m, ds, store, plan = _plan(root, sr, source_only=True)
    if not m.get("baseline_ready"):
        raise ValueError("finish baseline before reviewing the paired sources")
    original = {}
    for entry in sources:
        case = _case(entry, ds, True)
        task = case["task"]
        if task in original:
            raise ValueError("duplicate review task")
        original[task] = (case, entry["trajectory"])
    if original.keys() != {row["task"] for row in plan["source"]}:
        raise ValueError("review requires the entire frozen source cohort")
    shared = _share(store)
    labels = _wave(sr, shared, plan, "source", "baseline", plan["base"])
    rows = []
    entries = []
    groups = {}
    linked = (
        mining._incident_groups(
            {x["task"]: x["task"] for x in plan["source"]},
            {x["task"]: x["incident_id"] for x in plan["source"]},
        )
        if brief
        else {}
    )
    for i, (row, right) in enumerate(zip(plan["source"], labels, strict=True)):
        case, path = original[row["task"]]
        source = ev.load_trajectory(path)
        if "initial" in row:
            case["initial"] = initial_observation(source, case, ds)
        if dict(case, case_id=row["case_id"]) != row:
            raise ValueError(
                "original trajectory, incident or scoring conditions differ from source plan"
            )
        baseline = _read(shared / "baseline" / "source" / f"q{i:04}.measurement.json")["trajectory"]
        if source.get("session_id") == baseline["session_id"]:
            raise ValueError("expected a fresh baseline")
        left = ev.build_label(
            source,
            row["truth"],
            dataset=ds,
            full_truth=row["full"],
            time_tolerance_minutes=row["tolerance"],
        )
        rows.append(feedback.source_pair(i, source, baseline, left, right))
        if brief:
            entry, events = source_brief.evidence(
                row, rows[-1]["query"], source, baseline, left, right
            )
            entry["group"] = groups.setdefault(linked[row["task"]], len(groups) + 1)
            entries.append((entry, events))
    counts = {key: sum(r["state"] == key for r in rows) for key in feedback.SOURCE_STATES}
    report = dict(counts=counts, cases=rows)
    _save(sr / "source_review.json", report)
    markdown = feedback.source_markdown(rows)
    (sr / "source_review.md").write_text(markdown)
    if brief:
        return source_brief.write(
            shared, report, entries, markdown, include_controls="initial" in plan["source"][0]
        )
    return report


def read_public_verdict(path, number):
    """Rebuild only allowed aggregate fields. This display can never authorize promotion."""
    if path.is_symlink():
        raise ValueError("expected a regular public verdict")
    raw = _read(path)

    def side(key):
        return dict(
            top1_accuracy=raw["top1_accuracy"][key],
            mean_total_tokens=raw["tokens"][key],
            n_cases=raw["n_cases"],
        )

    try:
        safe = public_verdict(side("before"), side("after"), number)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete public verdict") from exc
    if any(raw.get(k) != v for k, v in safe.items()):
        raise ValueError("public verifier fields disagree")
    return safe


def _current_verdict(sr, manifest, tag, fp):
    """An earlier verifier rejection is irrelevant to a newly revised source candidate."""
    rounds = manifest["rounds"]
    matches = [
        e["round"]
        for e in manifest["history"]
        if e["event"] == "verifier_candidate" and e["source_round"] == rounds["evolver"]
    ]
    if not matches:
        return None
    if matches != [rounds["verifier"]] or manifest.get("verifier_candidate") != digest([tag, fp]):
        raise ValueError("public verdict does not match the current source candidate")
    path = sr / f"verifier_gate_r{matches[0]}.json"
    if not path.exists() and not path.is_symlink():
        return None
    return read_public_verdict(path, matches[0])


def refinement(root, sr):
    """Recompute source evidence. Only a projected aggregate can enter from the verifier."""
    m, ds, store, plan = _plan(root, sr, source_only=True)
    if not m.get("baseline_ready"):
        raise ValueError("finish the source baseline before review")
    shared = _share(store)
    records = proposals.audit(root, sr)
    fp = digest([stage.knowledge_fingerprint(sr, ds), records])
    tag = _round(sr, m, "evolver", fp, False)
    old = _wave(sr, shared, plan, "source", "baseline", plan["base"])
    new = _wave(sr, shared, plan, "source", tag, fp)
    if len({r["session_id"] for r in old + new}) != 2 * len(old):
        raise ValueError("reused session")
    edits = proposals.review_edits(root, sr)
    gate = ev.compare_batches(_metrics(old), _metrics(new))
    linked = mining._incident_groups(
        {x["task"]: x["task"] for x in plan["source"]},
        {x["task"]: x["incident_id"] for x in plan["source"]},
    )
    groups = {}
    cases = []
    entries = []
    for i, (row, left, right) in enumerate(zip(plan["source"], old, new, strict=True)):
        key = f"q{i:04}"
        path = f"{key}.measurement.json"
        baseline = _read(shared / "baseline" / "source" / path)["trajectory"]
        candidate = _read(shared / tag / "source" / path)["trajectory"]
        cases.append(
            feedback.inspect_pair(
                key, baseline, candidate, left, right, edits, initial=row.get("initial")
            )
        )
        entry, events = source_brief.evidence(
            row, key, candidate, baseline, right, left, candidate=True
        )
        entry["group"] = groups.setdefault(linked[row["task"]], len(groups) + 1)
        entries.append((entry, events))
    n = m["rounds"]["evolver"]
    report = dict(round=n, gate=gate, edits=edits, cases=cases)
    markdown = feedback.render(n, cases, gate)
    decision = "source_rejected"
    if gate["strictly_better"]:
        decision = "awaiting_verifier"
        verdict = _current_verdict(sr, m, tag, fp)
        if verdict is not None:
            report["verifier"] = verdict
            decision = "verified" if verdict["non_regression"] else "verifier_rejected"
            markdown += feedback.verifier_note(verdict)
    remaining = all(
        m["rounds"][role] < min(3, m["limits"][f"max_{role}_rounds"])
        for role in ("verifier", "evolver")
    )
    packet = source_brief.write(
        shared, report, entries, markdown, include_controls="initial" in plan["source"][0]
    )
    return dict(
        packet,
        round=n,
        source_pass=gate["strictly_better"],
        decision=decision,
        can_refine=remaining and decision in {"source_rejected", "verifier_rejected"},
    )


def _metrics(labels, *, include_total=True):
    if not labels:
        raise ValueError("empty measurement")
    total = sum(r["cost"]["total_tokens"] for r in labels)
    metrics = dict(
        n_scored=len(labels),
        top1_accuracy=sum(r["score"]["Top1Correct"] for r in labels) / len(labels),
        mean_total_tokens=total / len(labels),
    )
    if include_total:
        metrics["total_tokens"] = total
    return metrics


def _compare(sr, store, plan, group, tag, fingerprint, run=False, changes=()):
    before = _wave(sr, store, plan, group, "baseline", plan["base"])
    after = _wave(sr, store, plan, group, tag, fingerprint, run)
    if len({r["session_id"] for r in before + after}) != 2 * len(before):
        raise ValueError("reused session")
    b, a = _metrics(before), _metrics(after)
    if group == "bed":
        return public_verdict(b, a, int(tag.split("-")[-1]))
    report = dict(gate=ev.compare_batches(b, a), gains=[], losses=[], cases=[])
    for i, (row, left, right) in enumerate(zip(plan[group], before, after, strict=True)):
        change = int(right["score"]["Top1Correct"]) - int(left["score"]["Top1Correct"])
        if change:
            report["gains" if change > 0 else "losses"].append(row["case_id"])
        if run:
            path = f"q{i:04}.measurement.json"
            original = _read(store / "baseline" / group / path)["trajectory"]
            candidate = _read(store / tag / group / path)["trajectory"]
            report["cases"].append(
                feedback.inspect_pair(
                    row["case_id"],
                    original,
                    candidate,
                    left,
                    right,
                    changes,
                    initial=row.get("initial"),
                )
            )
    if run:
        n = int(tag.split("-")[-1])
        (sr / f"evolver_selftest_r{n}.md").write_text(
            feedback.render(n, report["cases"], report["gate"])
        )
    return report


def _round(sr, m, role, fp, run, snapshot=None):
    n = m["rounds"][role]
    limit = min(3, m["limits"][f"max_{role}_rounds"])
    if run and m.get(role + "_candidate") != fp:
        if n >= limit:
            raise ValueError("refinement limit exhausted")
        if snapshot is not None:
            if any(
                entry.get("event") == "source_candidate"
                and entry.get("knowledge") == snapshot["knowledge"]
                for entry in m["history"]
            ):
                raise ValueError(
                    "candidate knowledge already measured or reserved, restore the current proposal set to resume"
                )
            m["history"].append(
                dict(at=stage._now(), event="source_candidate", round=n + 1, **snapshot)
            )
        if role == "verifier":
            m["history"].append(
                dict(
                    at=stage._now(),
                    event="verifier_candidate",
                    round=n + 1,
                    source_round=m["rounds"]["evolver"],
                )
            )
        n += 1
        m["rounds"][role] = n
        m[role + "_candidate"] = fp
        stage._write_manifest(sr, m)
    if not 1 <= n <= limit or m.get(role + "_candidate") != fp:
        raise ValueError("missing current candidate replay")
    return f"{role}-{n}"


def _gates(root, sr, phase, run):
    m, ds, store, plan = _plan(root, sr, source_only=phase == "source")
    shared = _share(store)
    source_plan = _source_plan(plan)
    if phase == "baseline":
        if stage.knowledge_fingerprint(sr, ds) != plan["base"] or any(m["rounds"].values()):
            raise ValueError("baseline requires pristine stage")
        source = _wave(sr, shared, source_plan, "source", "baseline", plan["base"], True)
        _wave(sr, store, plan, "bed", "baseline", plan["base"], True)
        m["baseline_ready"] = True
        stage._write_manifest(sr, m)
        return {"source": _metrics(source, include_total=False), "baseline_ready": True}
    if not m.get("baseline_ready"):
        raise ValueError("complete the pristine baseline before replay")
    records = proposals.audit(root, sr)
    knowledge = stage.knowledge_fingerprint(sr, ds)
    fp = digest([knowledge, records])
    reviewing = run and phase == "source"
    snapshot = dict(knowledge=knowledge, proposals=records)
    source_tag = _round(sr, m, "evolver", fp, reviewing, snapshot)
    changes = proposals.review_edits(root, sr) if reviewing else ()
    inner = _compare(sr, shared, source_plan, "source", source_tag, fp, reviewing, changes)
    if phase == "source":
        _save(sr / f"evolver_selftest_r{m['rounds']['evolver']}.json", inner)
        return inner
    if not inner["gate"]["strictly_better"]:
        raise ValueError("source did not strictly improve")
    outer_fp = digest([source_tag, fp])
    bed_tag = _round(sr, m, "verifier", outer_fp, run)
    outer = _compare(sr, store, plan, "bed", bed_tag, outer_fp, run)
    if run:
        _save(sr / f"verifier_gate_r{m['rounds']['verifier']}.json", outer)
    return outer


def replay(root, sr, phase):
    if phase not in {"baseline", "source", "verify"}:
        raise ValueError("unknown phase")
    return _gates(root, sr, phase, True)


def authorize(root, sr):
    verdict = _gates(root, sr, "verify", False)
    if not verdict["non_regression"]:
        raise ValueError("verification bed regressed")
    return verdict
