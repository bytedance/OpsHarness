#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Audit supplied metadata and manifests; no benchmark claims are inferred from examples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

try:
    from .select_verification_bed import canonical, incident_key, instant, load_catalog, query_key
except ImportError:  # direct execution from the repository root
    from select_verification_bed import canonical, incident_key, instant, load_catalog, query_key


def counts(items):
    return [{"key": list(k), "count": n} for k, n in sorted(Counter(items).items()) if n > 1]


def task_key(row):
    return row["dataset"], row["system"], " ".join(row["task"].split())


def novelty(history, test, family_scope="system"):
    def family(row):
        scope = (row["dataset"], row["system"]) if family_scope == "system" else (row["dataset"],)
        return (*scope, row["fault_family"])
    families = {family(r) for r in history}
    templates = {(family(r), r["fault_template"]) for r in history}
    incidents = {incident_key(r): r for r in test}
    result = Counter()
    for row in incidents.values():
        if family(row) not in families:
            result["unseen_family"] += 1
        elif (family(row), row["fault_template"]) not in templates:
            result["unseen_template_in_seen_family"] += 1
        else:
            result["seen_template"] += 1
    total = len(incidents)
    categories = {k: result[k] for k in ("unseen_family", "unseen_template_in_seen_family", "seen_template")}
    categories["unseen_template_total"] = result["unseen_family"] + result["unseen_template_in_seen_family"]
    return {"family_scope": family_scope, "test_unique_incidents": total,
            "test_unique_queries": len({query_key(r) for r in test}),
            "counts": categories,
            "percent_of_unique_incidents": {k: (100 * v / total if total else None) for k, v in categories.items()}}


def overlap_windows(left, right=None):
    """Half-open [start,end), same dataset/system, unique incident pairs."""
    # Sweep each scope independently. End events precede starts at the same
    # instant, so touching windows are never paired.
    scopes = defaultdict(list)
    for side, rows in enumerate((left,) if right is None else (left, right)):
        unique = {incident_key(r): r for r in rows}
        for index, (key, row) in enumerate(unique.items()):
            start, end = instant(row["start"]), instant(row["end"])
            if end <= start:
                continue
            scopes[key[:2]].extend(((start, 1, side, index, key, end),
                                    (end, 0, side, index, key, end)))
    found = []
    for events in scopes.values():
        active = ({}, {})
        for when, starting, side, index, key, end in sorted(events):
            if not starting:
                del active[side][key]
                continue
            peers = active[0 if right is None else 1 - side]
            for other, (other_index, other_end) in peers.items():
                if other == key:
                    continue
                # Cross-split rows always retain their original side. Within
                # one split, retain the pair orientation of the input catalog.
                first = index < other_index if right is None else side == 0
                a, b = (key, other) if first else (other, key)
                found.append({"left": list(a), "right": list(b),
                              "overlap_seconds": (min(end, other_end) - when).total_seconds()})
            active[side][key] = (index, end)
    return sorted(found, key=canonical)


def turnover(manifests, rows=(), refresh_every=10, test_rows=(), history_rows=None):
    """Consecutive evolutions per dataset/system; repeated retries count once."""
    groups = defaultdict(dict)
    issues = []
    retries = 0
    reported_sources = set()
    catalog = {incident_key(r): r for r in rows}
    # The historical catalog is authoritative for gate membership. A supplied
    # verification export must not override the historical query's identity/task.
    queries = {query_key(r): r for r in (history_rows if history_rows is not None else rows)}
    tests = {incident_key(r) for r in test_rows}
    test_queries = {query_key(r) for r in test_rows}
    history_queries = ({query_key(r) for r in history_rows} if history_rows is not None else None)
    for path in manifests:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "opsharness.verification_bed-selection":
            raise ValueError(f"{path}: not a verification-bed selection manifest")
        p = data["parameters"]
        key = (p["dataset"], p["system"])
        evolution = p["evolution_id"]
        # A changed retry can reveal a new conflict. Count each incident once per evolution.
        sources = {(*key, i) for i in p["source_incident_ids"]}
        recorded = {(*key, i) for i in p.get("evaluation_test_incident_ids", [])}
        recorded.update(tuple(q[:3]) for q in p.get("evaluation_test_query_keys", [])
                        if isinstance(q, list) and len(q) == 4)
        for source in sorted((sources & tests) | (sources & recorded)):
            if (evolution, source) not in reported_sources:
                reported_sources.add((evolution, source))
                issues.append({"type": "manifest_source_test_leakage", "path": str(path),
                               "incident": list(source)})
        ids = {incident_key(r) for r in data["members"]}
        if len(ids) != len(data["members"]) or len(ids) != data["selected_incident_count"]:
            issues.append({"type": "invalid_manifest_membership", "path": str(path)})
        if len(ids) != p["size"]:
            issues.append({"type": "manifest_size_mismatch", "path": str(path)})
        if any(k[:2] != key for k in ids):
            issues.append({"type": "manifest_scope_mismatch", "path": str(path)})
        for member in data["members"]:
            ikey = incident_key(member)
            qkey = query_key(member)
            if member["incident_id"] in p["source_incident_ids"]:
                issues.append({"type": "manifest_source_leakage", "path": str(path), "incident": list(ikey)})
            if instant(member["resolved_at"]) > instant(p["cutoff"]):
                issues.append({"type": "manifest_future_resolution", "path": str(path), "incident": list(ikey)})
            if (ikey in tests or qkey in test_queries
                    or member["incident_id"] in p.get("evaluation_test_incident_ids", [])
                    or list(qkey) in p.get("evaluation_test_query_keys", [])):
                issues.append({"type": "manifest_evaluation_test_leakage", "path": str(path), "incident": list(ikey)})
            if history_queries is not None and qkey not in history_queries:
                issues.append({"type": "manifest_member_absent_from_history", "path": str(path), "query": list(qkey)})
            if qkey in queries:
                recorded = queries[qkey]
                if any(member[k] != recorded[k] for k in ("incident_id", "start", "end", "resolved_at", "task")):
                    issues.append({"type": "manifest_catalog_mismatch", "path": str(path), "query": list(qkey)})
                if recorded["status"] != "resolved":
                    issues.append({"type": "manifest_unresolved_member", "path": str(path), "query": list(qkey)})
            if ikey in catalog and catalog[ikey]["fault_family"] in p["excluded_families"]:
                issues.append({"type": "manifest_held_out_family_leakage", "path": str(path), "incident": list(ikey)})
        if evolution in groups[key]:
            retries += 1
            if groups[key][evolution]["data"] != data:
                issues.append({"type": "retry_manifest_changed", "evolution_id": evolution, "scope": list(key)})
            continue
        groups[key][evolution] = {"data": data, "ids": ids, "path": str(path)}
    adjacent = []
    for scope, evolutions in sorted(groups.items()):
        ordered = sorted(evolutions.items(), key=lambda e: (instant(e[1]["data"]["parameters"]["cutoff"]), e[0]))
        for (previous_id, previous), (current_id, current) in zip(ordered, ordered[1:]):
            prev_p, cur_p = previous["data"]["parameters"], current["data"]["parameters"]
            if instant(prev_p["cutoff"]) == instant(cur_p["cutoff"]):
                issues.append({"type": "ambiguous_evolution_order_equal_cutoff", "scope": list(scope), "evolutions": [previous_id, current_id]})
            common = previous["ids"] & current["ids"]
            union = previous["ids"] | current["ids"]
            resolved = {k for k, r in catalog.items() if k[:2] == scope and r["status"] == "resolved"
                        and instant(prev_p["cutoff"]) < instant(r["resolved_at"]) <= instant(cur_p["cutoff"])}
            adjacent.append({"scope": list(scope), "previous": previous_id, "current": current_id,
                             "intersection": len(common), "previous_size": len(previous["ids"]),
                             "current_size": len(current["ids"]), "union": len(union),
                             "newly_resolved_in_supplied_catalog": len(resolved),
                             "matches_requested_refresh_count": len(resolved) == refresh_every,
                             "retention_fraction": len(common) / len(current["ids"]) if current["ids"] else None,
                             "jaccard": len(common) / len(union) if union else None})
    numerator = sum(x["intersection"] for x in adjacent)
    denominator = sum(x["current_size"] for x in adjacent)
    return {"evolution_count": sum(len(x) for x in groups.values()), "retry_snapshots_ignored": retries,
            "adjacent_pair_count": len(adjacent), "adjacent": adjacent,
            "overlap_numerator": numerator, "overlap_denominator": denominator,
            "overlap_fraction": numerator / denominator if denominator else None,
            "turnover_fraction": 1 - numerator / denominator if denominator else None,
            "denominator_definition": "sum of later verification-bed sizes across adjacent evolutions within each dataset/system",
            "expected_newly_resolved_per_refresh": refresh_every,
            "cadence_caveat": "Counts use supplied catalog only; mismatch may indicate incomplete logs, not an established protocol violation.",
            "issues": issues}


def audit(splits, held_out_families=(), family_scope="system", manifests=(), refresh_every=10, temporal=False):
    checks = {}
    violations = []
    seen_metadata = {}
    seen_queries = {}
    history_queries = {query_key(r) for r in splits.get("history", [])}
    for name, rows in splits.items():
        if name in ("history", "test") and not rows:
            violations.append({"type": "empty_required_split", "split": name})
        for row in rows:
            key = incident_key(row)
            metadata = {k: row[k] for k in ("fault_family", "fault_template", "start", "end", "resolved_at", "status")}
            if key in seen_metadata and seen_metadata[key] != metadata:
                violations.append({"type": "inconsistent_cross_split_incident_metadata", "split": name, "incident": list(key)})
            seen_metadata[key] = metadata
            qkey = query_key(row)
            query_metadata = {k: row[k] for k in ("start", "end", "resolved_at", "status", "task")}
            if qkey in seen_queries and seen_queries[qkey] != query_metadata:
                violations.append({"type": "inconsistent_cross_split_query_metadata", "split": name, "query": list(qkey)})
            seen_queries[qkey] = query_metadata
            if name in ("source", "verification") and qkey not in history_queries:
                violations.append({"type": "member_absent_from_history", "split": name, "query": list(qkey)})
        repeated = counts(incident_key(r) for r in rows)
        duplicate_queries = counts(query_key(r) for r in rows)
        duplicate_tasks = counts(task_key(r) for r in rows)
        checks[name] = {"row_count": len(rows), "unique_incidents": len({incident_key(r) for r in rows}),
                        "unique_queries": len({query_key(r) for r in rows}),
                        "repeated_incidents": repeated, "duplicate_query_ids": duplicate_queries,
                        "duplicate_query_text": duplicate_tasks, "overlapping_incident_windows": overlap_windows(rows)}
        if duplicate_queries or duplicate_tasks:
            violations.append({"type": "duplicate_queries", "split": name})
    cross = []
    for (an, ar), (bn, br) in combinations(splits.items(), 2):
        ids = sorted({incident_key(r) for r in ar} & {incident_key(r) for r in br})
        queries = sorted({query_key(r) for r in ar} & {query_key(r) for r in br})
        texts = sorted({task_key(r) for r in ar} & {task_key(r) for r in br})
        windows = overlap_windows(ar, br)
        cross.append({"left": an, "right": bn, "shared_incidents": ids,
                      "shared_query_ids": queries, "shared_query_text": texts,
                      "overlapping_incident_windows": windows})
        # Source and verification may be legitimate subsets of the accumulated history.
        separation_required = "test" in (an, bn) or {an, bn} == {"source", "verification"}
        if separation_required and (ids or queries or texts):
            violations.append({"type": "split_leakage", "left": an, "right": bn})
        # Time overlap is evidence to inspect, not proof two different incidents are equal.
    held_out = {f.strip().upper() for f in held_out_families}
    family_leaks = []
    for name, rows in splits.items():
        bad = [r for r in rows if held_out and ((name == "test" and r["fault_family"] not in held_out)
                                               or (name != "test" and r["fault_family"] in held_out))]
        if bad:
            family_leaks.append({"split": name, "incidents": sorted({incident_key(r) for r in bad})})
    if family_leaks:
        violations.append({"type": "fault_family_disjointness_failed"})
    temporal_checks = []
    if temporal:
        history = splits.get("history", [])
        test = splits.get("test", [])
        scopes = sorted({(r["dataset"], r["system"]) for r in history + test})
        for scope in scopes:
            past = [r for r in history if (r["dataset"], r["system"]) == scope]
            future = [r for r in test if (r["dataset"], r["system"]) == scope]
            chronological = bool(past and future) and max(instant(r["start"]) for r in past) < min(instant(r["start"]) for r in future)
            expected = (len(past) + len(future)) * 4 // 5
            temporal_checks.append({"scope": list(scope), "history_queries": len(past), "test_queries": len(future),
                                    "history_before_test": chronological, "matches_80_20_query_count": len(past) == expected})
            if not chronological or len(past) != expected:
                violations.append({"type": "temporal_80_20_split_failed", "scope": list(scope)})
    turn = turnover(manifests, [r for rows in splits.values() for r in rows], refresh_every,
                    test_rows=splits.get("test", []), history_rows=splits.get("history"))
    violations.extend(turn["issues"])
    return {"schema_version": 1, "kind": "opsharness.split-audit", "split_checks": checks,
            "coverage": {"supplied_splits": sorted(splits),
                         "verification_catalog_supplied": "verification" in splits,
                         "source_catalog_supplied": "source" in splits,
                         "verdict_scope": "Only the supplied metadata/manifests; omitted run records are not evidence of disjointness."},
            "cross_split_checks": cross,
            "temporal_checks": temporal_checks,
            "novelty": novelty(splits.get("history", []), splits.get("test", []), family_scope),
            "held_out_families": sorted(held_out), "family_disjoint_violations": family_leaks,
            "turnover": turn, "violations": violations, "passed": not violations,
            "limitations": ["Repeated incident IDs with distinct queries are reported, not treated as independent incidents.",
                            "Temporal overlap is flagged for manual review; it does not by itself prove identity/leakage.",
                            "Task matching normalizes whitespace only; semantic paraphrases and ID aliases need upstream canonicalization.",
                            "Refresh cadence is calculated from supplied resolution logs and selection manifests."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", help="warm-up / accumulated resolved incident catalog")
    parser.add_argument("--test")
    parser.add_argument("--catalog", help="full private metadata catalog, used with --evaluation-split")
    parser.add_argument("--evaluation-split", help="testbed.json from select_testbed.py; implies --temporal")
    parser.add_argument("--source")
    parser.add_argument("--verification")
    parser.add_argument("--held-out-family", action="append", default=[])
    parser.add_argument("--family-scope", choices=("system", "dataset"), default="system")
    parser.add_argument("--manifests", nargs="*", default=[])
    parser.add_argument("--refresh-every", type=int, default=10, help="expected newly resolved incidents between evolution cutoffs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict", action="store_true", help="exit 1 for reported leakage/duplicate/retry violations")
    parser.add_argument("--temporal", action="store_true", help="also check per-system occurrence-time order and floor(80%%) history counts")
    args = parser.parse_args()
    try:
        if args.evaluation_split or args.catalog:
            if not (args.evaluation_split and args.catalog) or args.history or args.test:
                raise ValueError("use --catalog with --evaluation-split, or use --history with --test")
            try:
                from .select_testbed import split_queries
            except ImportError:
                from select_testbed import split_queries
            rows = load_catalog(args.catalog)
            manifest = json.loads(Path(args.evaluation_split).read_text(encoding="utf-8"))
            if manifest != split_queries(rows):
                raise ValueError("evaluation split does not match the supplied query catalog and temporal selection policy")
            index = {query_key(r): r for r in rows}
            splits = {name: [index[query_key(r)] for r in manifest[name]] for name in ("history", "test")}
            args.temporal = True
        else:
            if not (args.history and args.test):
                raise ValueError("--history and --test are required without --evaluation-split")
            splits = {name: load_catalog(getattr(args, name)) for name in ("history", "test")}
        splits.update({name: load_catalog(getattr(args, name)) for name in ("source", "verification") if getattr(args, name)})
        if args.refresh_every < 1:
            raise ValueError("refresh-every must be positive")
        result = audit(splits, args.held_out_family, args.family_scope, args.manifests, args.refresh_every, args.temporal)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(output), "passed": result["passed"], "violations": len(result["violations"])}))
        return 1 if args.strict and not result["passed"] else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
