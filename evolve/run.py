#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""OpsHarness Evolve/Evaluate — deterministic substrate for the skills.

The *reasoning* (read the ground-truth source, decide which entry matches a trajectory,
judge correctness when naming is fuzzy, decide what to distil) belongs to the agent. This
CLI does the mechanical, objective parts so the agent leans on facts:

    python evolve/run.py init                              # scaffold knowledge L2/L3 + evolve dirs
    python evolve/run.py materialise [--session-id ID] [--project P]   # session → diagnose trajectory paths
    python evolve/run.py read-gt --path <DIR-or-FILE>      # dump ground-truth/feedback content to read
    python evolve/run.py label --trajectory T.json --component C [--reason R] [...]   # write T.label.json
    python evolve/run.py aggregate [TRAJ.json ...] [--session-id ID]   # roll up label.json → accuracy+cost
    python evolve/run.py compare --before B.json --after A.json        # gate two aggregates
    python evolve/run.py batch --show | --add ... | --set-baseline ... | --baseline-agg
    python evolve/run.py stage create|list|show|diff|run|bump|promote|destroy ...

``read-gt`` only surfaces content (no parsing) — the evaluate agent matches semantically.
``label`` attaches the agent-supplied truth + a deterministic verdict + cost as a sidecar
``<trajectory>.label.json`` (an *evaluated trajectory*). ``stage`` manages the isolated
sandbox harness copies the evolve loop tests in (see ``evolve/stage.py``). A
machine-readable JSON summary is printed between the SUMMARY markers for the skills to
parse.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evolve import evaluate as ev  # noqa: E402
from evolve import groundtruth, mining, proposals  # noqa: E402
from evolve import stage as stage_mod  # noqa: E402
from tools import _utils  # noqa: E402

_PLAYBOOK_TEMPLATE = """# Diagnose Playbook — {ds} (dataset-specific skeleton)

Evolved, dataset-specific corrections to the universal diagnose workflow. The agent
reads this **in addition to** `skills/diagnose/SKILL.md` — it does not replace it.
Keep entries general (patterns, not memorised case→answer mappings).

## Workflow skeleton (what works on this dataset)
## Stage-specific tuning
"""

_RULES_TEMPLATE = """# Diagnostic Rules / Notes — {ds}

Mined if-else style rules and observations (the "notes"). Each rule must be a **general
pattern** with its evidence and confidence — never "for window T the answer is X".

| # | When (condition) | Then (lean toward) | Evidence / cases | Confidence |
|---|------------------|--------------------|------------------|------------|
"""

_L3_README = """# L3 — Distilled exemplar cases ({ds})

One file per gold case (`case_<slug>.md`): a *pruned* trajectory of a correct, low-cost
diagnosis — the key moves only, dead-ends removed. Distil patterns, not answers.
"""


def cmd_init(dataset: str) -> dict:
    base = _utils.dataset_dir(dataset)
    created = []
    for sub in ("evolve/proposals", "evolve/applied", "evolve/rejected",
                "knowledge/L2/operations", "knowledge/L2/tools", "knowledge/L3"):
        d = base / sub
        d.mkdir(parents=True, exist_ok=True)
        created.append(str(d))

    def _seed(rel: str, content: str):
        p = base / rel
        if not p.exists():
            p.write_text(content, encoding="utf-8")
            created.append(str(p))

    tb = base / "evolve" / "test_batch.json"
    if not tb.exists():
        tb.write_text(json.dumps({"dataset": dataset, "cases": []},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
        created.append(str(tb))
    led = base / "evolve" / "ledger.md"
    if not led.exists():
        led.write_text(f"# Evolve Ledger — {dataset}\n\n"
                       "| date | action | target | verifier | result |\n"
                       "|------|--------|--------|----------|--------|\n",
                       encoding="utf-8")
        created.append(str(led))
    _seed("knowledge/L2/playbook.md", _PLAYBOOK_TEMPLATE.format(ds=dataset))
    _seed("knowledge/L2/rules.md", _RULES_TEMPLATE.format(ds=dataset))
    _seed("knowledge/L3/README.md", _L3_README.format(ds=dataset))
    return {"dataset": dataset, "created": created}


def _materialise(session_id: str | None, project: str | None) -> list[dict]:
    """Run observability (no Jaeger push) and return the diagnose trajectories' info."""
    cmd = [sys.executable, str(_PROJECT_ROOT / "observability" / "run.py"),
           "--no-push", "--json"]
    if session_id:
        cmd += ["--session-id", session_id]
    if project:
        cmd += ["--project", project]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"observability failed: {res.stderr.strip() or res.stdout.strip()}")
    summary = json.loads(res.stdout)
    return [t for t in summary.get("trajectories", []) if t.get("skill") == "diagnose"]


def cmd_label(args, dataset: str) -> dict:
    traj = ev.load_trajectory(args.trajectory)
    # Truth is the standardized unified shape. Either a multi-fault --root-causes JSON
    # list, or the flat single-fault --component/--reason/--rc-time (with an optional
    # per-case --time-tolerance-minutes). A null axis means it is not scored.
    truth = None
    if getattr(args, "root_causes", None):
        try:
            truth = json.loads(args.root_causes)
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"--root-causes must be a JSON list of roots: {e}")
    elif args.component or args.reason or args.rc_time:
        truth = {"component": args.component, "reason": args.reason,
                 "rc_time": args.rc_time}
        if args.time_tolerance_minutes is not None:
            truth["time_tolerance_minutes"] = args.time_tolerance_minutes
    # The COMPLETE incident root cause (all elements from the record — even fields the
    # query did not grade). Stored as `full_ground_truth` for richer evolve mining; the
    # verdict is still scored ONLY against the query-asked `truth`.
    full_truth, ft_error = None, None
    if getattr(args, "full_truth", None):
        try:
            full_truth = json.loads(args.full_truth)
        except (json.JSONDecodeError, TypeError):
            ft_error = "could not parse --full-truth JSON"
    label = ev.build_label(
        traj, truth, dataset=dataset,
        time_tolerance_minutes=args.time_tolerance_minutes
        if args.time_tolerance_minutes is not None else 1,
        full_truth=full_truth,
        traj_file=Path(args.trajectory).name,
        gt_source=args.gt_source, match_note=args.match_note,
        correct=args.correct, notes=args.notes)
    if ft_error:
        label["full_truth_error"] = ft_error
    out = ev.write_label(args.trajectory, label)
    return {"label_path": str(out), "label": label}


def cmd_aggregate(paths: list[str], session_id: str | None, project: str | None,
                  dataset: str) -> dict:
    traj_paths = list(paths)
    if session_id or not traj_paths:
        traj_paths = [t["json"] for t in _materialise(session_id, project)]
    labels, missing = [], []
    for p in traj_paths:
        lab = ev.load_label(p)
        (labels.append(lab) if lab else missing.append(str(p)))
    return {"dataset": dataset, "n_trajectories": len(traj_paths),
            "n_labeled": len(labels), "unlabeled": missing,
            "labels": labels, "aggregate": ev.aggregate(labels)}


def _comparison_input(path: str) -> tuple[dict, int | None]:
    """Check any supplied inventory before discarding the aggregate wrapper."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected an aggregate object")
    metrics = data.get("aggregate", data.get("baseline_aggregate", data))
    if not isinstance(metrics, dict):
        raise ValueError("expected an aggregate object")

    # Bare historical aggregates can lack counts. Never infer a count from a mean.
    count = None
    for record in (data, metrics):
        for key in ("unlabeled", "missing_baseline", "stale_baseline"):
            if key in record and record[key] != []:
                raise ValueError(f"{key} must be empty before comparing batches")
        for key in ("n_cases", "n_trajectories", "n_labeled", "n_labels", "n_scored"):
            if key not in record:
                continue
            n = record[key]
            if type(n) is not int or n < 1 or (count is not None and count != n):
                raise ValueError(f"incomplete or inconsistent batch counts: {key}")
            count = n
    return metrics, count


def cmd_batch(args, dataset: str) -> dict:
    tb_path = _utils.dataset_dir(dataset) / "evolve" / "test_batch.json"
    if not tb_path.exists():
        cmd_init(dataset)
    batch = json.loads(tb_path.read_text())
    cases = batch.setdefault("cases", [])

    if args.add:
        if not args.time_range:
            raise ValueError("--add requires --time-range")
        case = {
            "case_id": args.id or f"case_{len(cases) + 1:02d}",
            "time_range": args.time_range,
            # `task` is what a staged diagnosis is given VERBATIM — keep it
            # truth-free. `desc`/`truth` are verifier-side state, never prompted.
            "task": args.task or f"{args.time_range}, anomaly in this window",
            "desc": args.desc or "",
        }
        if args.component or args.reason or args.rc_time:
            case["truth"] = {"component": args.component, "reason": args.reason,
                             "rc_time": args.rc_time}
        cases.append(case)

    if args.set_baseline is not None:
        case = cases[args.set_baseline]
        if args.trajectory:
            lab = ev.load_label(args.trajectory)
            if lab is None:
                raise FileNotFoundError(f"no label.json beside {args.trajectory}")
            src = str(ev.label_path_for(args.trajectory))
        elif args.label:
            lab = json.loads(Path(args.label).read_text())
            src = str(args.label)
        else:
            raise ValueError("--set-baseline requires --trajectory or --label")
        case["baseline"] = {
            "score": lab.get("score"), "score_merged": lab.get("score_merged"),
            "verdict": lab.get("verdict"), "cost": lab.get("cost"),
            "cost_score": lab.get("cost_score"), "source": src,
            "fingerprint": stage_mod.knowledge_fingerprint(_PROJECT_ROOT, dataset),
            "note": args.note, "measured_at": lab.get("evaluated_at"),
        }

    if args.add or args.set_baseline is not None:
        tb_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    out = {"dataset": dataset, "path": str(tb_path),
           "n_cases": len(cases), "batch": batch}

    if args.baseline_agg:
        live_fp = stage_mod.knowledge_fingerprint(_PROJECT_ROOT, dataset)
        with_bl = [c for c in cases if c.get("baseline")]
        out["baseline_aggregate"] = ev.aggregate([c["baseline"] for c in with_bl])
        out["baseline_cases"] = [c["case_id"] for c in with_bl]
        out["missing_baseline"] = [c.get("case_id") for c in cases
                                   if not c.get("baseline")]
        out["stale_baseline"] = [c["case_id"] for c in with_bl
                                 if c["baseline"].get("fingerprint") != live_fp]
        out["live_fingerprint"] = live_fp
    return out


def cmd_stage(args, dataset: str) -> dict:
    root = _PROJECT_ROOT
    if args.action == "create":
        limits = {}
        if args.max_evolver_rounds:
            limits["max_evolver_rounds"] = args.max_evolver_rounds
        if args.max_verifier_rounds:
            limits["max_verifier_rounds"] = args.max_verifier_rounds
        return stage_mod.create_stage(root, dataset, limits=limits or None)
    if args.action == "list":
        return {"stages": stage_mod.list_stages(root)}
    if not args.stage:
        raise ValueError(f"stage {args.action} requires --stage <id-or-path>")
    if args.action == "show":
        sr = stage_mod.resolve_stage(root, args.stage)
        return {"stage_root": str(sr), **stage_mod._read_manifest(sr)}
    if args.action in ("plan", "review", "brief", "refine", "draft", "replay"):
        from evolve import verification
        sr = stage_mod.resolve_stage(root, args.stage)
        if stage_mod._read_manifest(sr)["dataset"] != dataset:
            raise ValueError("stage and active dataset differ")
        if args.action == "refine":
            return verification.refinement(root, sr)
        if args.action in ("plan", "review", "brief", "draft"):
            if args.source:
                sources = verification.source_manifest(dataset, args.source)
            elif args.source_manifest:
                sources = json.loads(Path(args.source_manifest).read_text())["cases"]
            elif args.action == "draft":
                sources = None
            else:
                raise ValueError("expected evaluated --source files or --source-manifest")
            if args.action == "draft":
                from evolve import authorship
                if not args.proposal or len(args.proposal) != 1:
                    raise ValueError("stage draft needs one --proposal id")
                return authorship.draft(root, sr, args.proposal[0], args.response,
                                        args.brief_digest, sources)
            if args.action in ("review", "brief"):
                return verification.review(root, sr, sources, brief=args.action == "brief")
            return verification.prepare(root, sr, sources, args.agent_cli,
                                        args.model, args.effort)
        return verification.replay(root, sr, args.phase)
    if args.action in ("apply", "audit"):
        sr = stage_mod.resolve_stage(root, args.stage)
        if stage_mod._read_manifest(sr)["dataset"] != dataset:
            raise ValueError("stage and active dataset differ")
        if args.action == "apply":
            return proposals.apply(root, sr, args.proposal)
        return {"applied": proposals.audit(root, sr)}
    if args.action == "diff":
        return stage_mod.diff_stage(root, args.stage)
    if args.action == "bump":
        if not args.role:
            raise ValueError("stage bump requires --role evolver|verifier")
        return stage_mod.bump_round(root, args.stage, args.role)
    if args.action == "promote":
        return stage_mod.promote_stage(root, args.stage)
    if args.action == "destroy":
        return stage_mod.destroy_stage(root, args.stage)
    if args.action == "runs":
        sr = stage_mod.resolve_stage(root, args.stage)
        runs_dir = sr / ".runs" / args.tag
        summary = runs_dir / "_summary.json"
        if args.wait:
            import time
            deadline = time.time() + args.max_wait
            while not summary.exists() and time.time() < deadline:
                time.sleep(15)
        done = sorted(p.stem for p in runs_dir.glob("*.json") if p.stem != "_summary")
        out = {"stage_root": str(sr), "tag": args.tag, "cases_done": done,
               "finished": summary.exists()}
        if summary.exists():
            out["summary"] = json.loads(summary.read_text())
        return out
    if args.action == "run":
        cases = []
        for spec in args.case or []:
            cid, sep, task = spec.partition("::")
            cases.append({"case_id": cid, "task": task} if sep
                         else {"task": spec})
        if args.from_batch:
            tb = _utils.dataset_dir(dataset) / "evolve" / "test_batch.json"
            for c in json.loads(tb.read_text()).get("cases", []):
                cases.append({"case_id": c.get("case_id"),
                              "task": c.get("task")
                              or f"{c['time_range']}, anomaly in this window"})
        if not cases:
            raise ValueError("stage run needs --case 'id::task' ... or --from-batch")
        if args.detach:
            # A wave takes minutes-per-case — far past an agent's tool-call timeout.
            # Re-exec this same command minus --detach as a detached process; poll
            # progress with `stage runs --stage <id> --tag <tag>`.
            sr = stage_mod.resolve_stage(root, args.stage)
            runs_dir = sr / ".runs" / args.tag
            runs_dir.mkdir(parents=True, exist_ok=True)
            cmd = [a for a in sys.argv if a != "--detach"]
            log = (runs_dir / "_runner.log").open("w")
            proc = subprocess.Popen([sys.executable] + cmd, cwd=_PROJECT_ROOT,
                                    stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            return {"detached": True, "pid": proc.pid, "tag": args.tag,
                    "n_cases": len(cases), "runs_dir": str(runs_dir),
                    "poll_with": f"python evolve/run.py stage runs --stage "
                                 f"{args.stage} --tag {args.tag}"}
        return stage_mod.run_cases(
            root, args.stage, cases, tag=args.tag, parallel=args.parallel,
            timeout=args.timeout, model=args.model, agent_cli=args.agent_cli,
            effort=getattr(args, "effort", None))
    raise ValueError(f"unknown stage action {args.action!r}")


def _emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("\n===OPSHARNESS_EVOLVE_SUMMARY===")
    print(json.dumps(payload, ensure_ascii=False))
    print("===END_SUMMARY===")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpsHarness Evolve/Evaluate substrate")
    ap.add_argument("--dataset", help="dataset name (default: active)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="scaffold knowledge L2/L3 + evolve dirs")

    mat = sub.add_parser("materialise", help="session → diagnose trajectory paths")
    mat.add_argument("--session-id")
    mat.add_argument("--project", help="path/cwd or ~/.claude/projects folder")

    rg = sub.add_parser("read-gt", help="dump ground-truth/feedback content to read")
    rg.add_argument("--path", required=True, help="GT file OR its containing directory")
    rg.add_argument("--max-bytes", type=int, default=200_000)
    rg.add_argument("--max-rows", type=int, default=500)

    lb = sub.add_parser("label", help="attach agent-supplied truth → <traj>.label.json")
    lb.add_argument("--trajectory", required=True)
    lb.add_argument("--component")
    lb.add_argument("--reason")
    lb.add_argument("--rc-time", dest="rc_time")
    lb.add_argument("--root-causes", dest="root_causes",
                    help="multi-fault truth: JSON list of unified roots "
                         '([{"root cause component","root cause reason",'
                         '"root cause occurrence datetime","time_tolerance_minutes"}])')
    lb.add_argument("--time-tolerance-minutes", dest="time_tolerance_minutes",
                    type=int, default=None,
                    help="time match tolerance in minutes (default 1)")
    lb.add_argument("--gt-source")
    lb.add_argument("--match-note")
    lb.add_argument("--correct", choices=["auto", "yes", "no"], default="auto")
    lb.add_argument("--notes")
    lb.add_argument("--full-truth", dest="full_truth",
                    help="JSON of the COMPLETE incident root cause "
                         '({"component","reason","rc_time"}) incl. fields the query did '
                         "not grade — stored for richer evolve mining; the verdict is "
                         "still scored only against --component/--reason/--rc-time")

    mn = sub.add_parser("mine", help="index explicit evaluated source diagnoses for the evolver")
    mn.add_argument("paths", nargs="+", help="source trajectory JSONs, never B/T")

    agg = sub.add_parser("aggregate", help="roll up label.json → accuracy + cost")
    agg.add_argument("paths", nargs="*",
                     help="trajectory paths, e.g. trajectory_*_diagnose.json (exclude .label.json)")
    agg.add_argument("--session-id")
    agg.add_argument("--project")

    ba = sub.add_parser("batch", help="verifier-maintained verification bed B (not evaluation testbed T)")
    ba.add_argument("--show", action="store_true")
    ba.add_argument("--add", action="store_true")
    ba.add_argument("--id", help="case id (with --add)")
    ba.add_argument("--time-range")
    ba.add_argument("--task", help="truth-free diagnose task string (with --add)")
    ba.add_argument("--desc")
    ba.add_argument("--component", help="truth component (verifier-side, with --add)")
    ba.add_argument("--reason", help="truth reason (verifier-side, with --add)")
    ba.add_argument("--rc-time", dest="rc_time", help="truth time (with --add)")
    ba.add_argument("--set-baseline", type=int, metavar="INDEX",
                    help="record case INDEX's baseline from --trajectory/--label")
    ba.add_argument("--trajectory", help="trajectory whose label.json is the baseline")
    ba.add_argument("--label", help="a label.json (or label-shaped) file as baseline")
    ba.add_argument("--note", help="baseline provenance note")
    ba.add_argument("--baseline-agg", action="store_true",
                    help="aggregate stored baselines + staleness check")

    cp = sub.add_parser("compare", help="gate: compare two aggregate JSON files")
    cp.add_argument("--before", required=True, help="JSON file with the before aggregate")
    cp.add_argument("--after", required=True, help="JSON file with the after aggregate")

    st = sub.add_parser("stage", help="isolated stage environments (evolved harness)")
    st.add_argument("action", choices=["create", "list", "show", "diff", "apply", "audit", "plan", "review", "brief", "refine", "draft", "replay", "run",
                                       "runs", "bump", "promote", "destroy"])
    st.add_argument("--detach", action="store_true",
                    help="run the wave as a detached process; poll with `stage runs`")
    st.add_argument("--wait", action="store_true",
                    help="(runs) block until the wave finishes or --max-wait elapses")
    st.add_argument("--max-wait", type=int, default=540,
                    help="(runs --wait) max seconds to block per call (default 540)")
    st.add_argument("--stage", help="stage id or path")
    source_input = st.add_mutually_exclusive_group()
    source_input.add_argument("--source", nargs="+", help="explicit source trajectory JSON files")
    source_input.add_argument("--source-manifest", help="private source cases JSON for plan")
    st.add_argument("--response", help="isolated author response JSON for stage draft")
    st.add_argument("--brief-digest", help="digest returned by source brief or refine")
    st.add_argument("--phase", choices=["baseline", "source", "verify"], help="formal replay")
    st.add_argument("--proposal", action="append", help="repeat for each retained proposal id")
    st.add_argument("--role", choices=["evolver", "verifier"], help="for bump")
    st.add_argument("--max-evolver-rounds", type=int)
    st.add_argument("--max-verifier-rounds", type=int)
    st.add_argument("--case", action="append",
                    help="'case_id::task' or bare task; repeatable (for run)")
    st.add_argument("--from-batch", action="store_true",
                    help="run all verification bed B cases (task strings only — no truth)")
    st.add_argument("--tag", default="run",
                    help="label for this wave, e.g. evolver-r1 / verifier-r1")
    st.add_argument("--parallel", type=int, default=1)
    st.add_argument("--timeout", type=int, default=2400, help="per-case seconds")
    st.add_argument("--model", help="model for the headless diagnoses")
    st.add_argument("--effort", help="reasoning effort for the headless diagnoses "
                                     "(low|medium|high|xhigh|max); else OPSHARNESS_STAGE_EFFORT")
    st.add_argument("--agent-cli", choices=["claude", "codex"], default="claude")

    args = ap.parse_args(argv)
    dataset = args.dataset or _utils.active_dataset()

    try:
        if args.cmd == "init":
            _emit(cmd_init(dataset))
        elif args.cmd == "materialise":
            _emit({"trajectories": _materialise(args.session_id, args.project)})
        elif args.cmd == "read-gt":
            _emit(groundtruth.read_source(args.path, args.max_bytes, args.max_rows))
        elif args.cmd == "label":
            _emit(cmd_label(args, dataset))
        elif args.cmd == "mine":
            _emit(mining.mine(dataset, args.paths))
        elif args.cmd == "aggregate":
            _emit(cmd_aggregate(args.paths, args.session_id, args.project, dataset))
        elif args.cmd == "compare":
            before, n = _comparison_input(args.before)
            after, m = _comparison_input(args.after)
            if n is not None and m is not None and n != m:
                raise ValueError("before/after case counts differ")
            _emit(ev.compare_batches(before, after))
        elif args.cmd == "batch":
            _emit(cmd_batch(args, dataset))
        elif args.cmd == "stage":
            _emit(cmd_stage(args, dataset))
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
