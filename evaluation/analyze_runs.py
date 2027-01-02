#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Repeated-run means/SD and paired, system-stratified incident-cluster bootstrap."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics

try:
    from .evaluate_predictions import (KEY_FIELDS, METRICS, digest, file_digest, identifier,
                                      load_rows, query_key, require, write_json)
except ImportError:  # direct invocation from any working directory
    from evaluate_predictions import (KEY_FIELDS, METRICS, digest, file_digest, identifier,
                                      load_rows, query_key, require, write_json)


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _add_system_breakdown(systems, clusters, lookup, runs, method, baseline):
    """Count paired query outcomes across runs, then weight systems equally."""
    totals = defaultdict(float)
    for system in systems:
        incidents = clusters[system["dataset"], system["system"]]
        outcomes = {name: Counter() for name in METRICS}
        for keys in incidents.values():
            for key in keys:
                for run in runs:
                    before = lookup[(baseline, run, *key)]["metrics"]
                    after = lookup[(method, run, *key)]["metrics"]
                    for name in METRICS:
                        outcomes[name][before[name], after[name]] += 1

        system["paired_metrics"] = {}
        for name, counts in outcomes.items():
            delta = 100 * (counts[0, 1] - counts[1, 0]) / sum(counts.values())
            totals[name] += delta
            system["paired_metrics"][name] = {
                "gained": counts[0, 1], "lost": counts[1, 0],
                "both_correct": counts[1, 1], "both_incorrect": counts[0, 0],
                "mean_difference_pp": delta,
            }

    for system in systems:
        for name, metric in system["paired_metrics"].items():
            metric["without_system_pp"] = (
                (totals[name] - metric["mean_difference_pp"]) / (len(systems) - 1)
                if len(systems) > 1 else None
            )


def analyze_rows(rows, *, method, baseline, bootstrap_samples=10000, confidence=0.95, seed=0,
                 system_breakdown=False):
    require(method != baseline, "method and baseline must differ")
    require(type(bootstrap_samples) is int and bootstrap_samples >= 2,
            "bootstrap_samples must be at least 2")
    require(isinstance(confidence, (int, float)) and 0 < confidence < 1,
            "confidence must be between 0 and 1")
    methods = (method, baseline)
    selected = [row for row in rows if row.get("method") in methods]
    lookup = {}
    signatures = {}
    policies = set()
    by_group = defaultdict(set)
    for row in selected:
        key = query_key(row)
        run = identifier(row, "run_id")
        full_key = (row["method"], run, *key)
        require(full_key not in lookup, f"duplicate scored query: {full_key}")
        require(row.get("schema_version") == 1, "unsupported scores schema_version")
        require(isinstance(row.get("metrics"), dict), "missing per-query metrics")
        for name in METRICS:
            value = row["metrics"].get(name)
            require(type(value) in (int, bool) and value in (0, 1),
                    f"per-query {name} must be binary, not an aggregate")
        require(row["metrics"]["A@1"] <= row["metrics"]["A@3"] <= row["metrics"]["A@5"],
                "TopK correctness must be nondecreasing")
        truth_digest = identifier(row, "truth_digest")
        require(isinstance(row.get("scoring_policy"), dict) and row["scoring_policy"],
                "missing scoring_policy")
        policy = digest(row["scoring_policy"])
        policies.add(policy)
        signature = (truth_digest, row.get("subset"))
        require(key not in signatures or signatures[key] == signature,
                f"truth/subset mismatch between paired observations: {key}")
        signatures[key] = signature
        by_group[(row["method"], run)].add(key)
        lookup[full_key] = row
    require(selected, "no selected method/baseline rows")
    require(len(policies) == 1, "cannot mix scoring policies or scorer versions")
    runs_by_method = {m: {run for meth, run in by_group if meth == m} for m in methods}
    require(runs_by_method[method] and runs_by_method[method] == runs_by_method[baseline],
            f"paired methods require identical nonempty run IDs: {runs_by_method}")
    runs = sorted(runs_by_method[method])
    expected = set(signatures)
    for group, keys in by_group.items():
        require(keys == expected, f"incomplete paired cohort for {group}: "
                f"missing {len(expected - keys)} queries; do not score only the intersection")
    clusters = defaultdict(lambda: defaultdict(list))
    for key in sorted(expected):
        clusters[key[:2]][key[2]].append(key)
    # Cluster sums preserve the original query weighting within each system.
    cluster_stats = {}
    for system, incidents in clusters.items():
        for incident, keys in incidents.items():
            for m in methods:
                for run in runs:
                    cluster_stats[(m, run, system, incident)] = (
                        len(keys), tuple(sum(lookup[(m, run, *key)]["metrics"][metric] for key in keys)
                                         for metric in METRICS))

    def macro(m, run, sample):
        result = [0.0] * len(METRICS)
        for system, incident_ids in sample.items():
            numerator = [0.0] * len(METRICS)
            denominator = 0
            for incident in incident_ids:
                count, sums = cluster_stats[(m, run, system, incident)]
                denominator += count
                numerator = [a + b for a, b in zip(numerator, sums)]
            result = [a + b / denominator for a, b in zip(result, numerator)]
        return tuple(value / len(sample) for value in result)

    observed_sample = {system: sorted(incidents) for system, incidents in sorted(clusters.items())}
    observed = {(m, run): macro(m, run, observed_sample) for m in methods for run in runs}
    run_summary = []
    for m in methods:
        metrics = {}
        for index, name in enumerate(METRICS):
            values = [observed[(m, run)][index] for run in runs]
            metrics[name] = {"mean": statistics.mean(values),
                             "sample_sd": statistics.stdev(values) if len(values) >= 2 else None}
        run_summary.append({"method": m, "n_runs": len(runs), "metrics": metrics,
                            "per_run": [{"run_id": run, "metrics": dict(zip(METRICS, observed[(m, run)]))}
                                        for run in runs]})
    # Both methods and all runs share the same sampled incidents. Their query
    # denominators therefore agree within each stratum. Sum paired numerators
    # across runs once; keep the query counts to weight unequal-size incidents.
    paired_strata = []
    for system, incidents in observed_sample.items():
        stratum = []
        for incident in incidents:
            count = len(clusters[system][incident])
            deltas = [sum(cluster_stats[(method, run, system, incident)][1][i]
                          - cluster_stats[(baseline, run, system, incident)][1][i]
                          for run in runs) for i in range(len(METRICS))]
            stratum.append((count, *deltas))
        paired_strata.append(stratum)

    rng = random.Random(seed)
    distributions = [[] for _ in METRICS]
    scale_pp = 100.0 / (len(paired_strata) * len(runs))
    for _ in range(bootstrap_samples):
        totals = [0.0] * len(METRICS)
        for stratum in paired_strata:
            draw = rng.choices(stratum, k=len(stratum))
            count, *deltas = map(sum, zip(*draw))
            for i, delta in enumerate(deltas):
                totals[i] += delta / count
        for i, total in enumerate(totals):
            distributions[i].append(scale_pp * total)
    alpha = (1.0 - confidence) / 2.0
    paired = {}
    for index, name in enumerate(METRICS):
        differences = [100.0 * (observed[(method, run)][index] - observed[(baseline, run)][index])
                       for run in runs]
        paired[name] = {
            "mean_difference_pp": statistics.mean(differences),
            "sample_sd_difference_pp": statistics.stdev(differences) if len(runs) >= 2 else None,
            "percentile_ci_pp": [percentile(distributions[index], alpha),
                                 percentile(distributions[index], 1.0 - alpha)],
            "per_run_difference_pp": dict(zip(runs, differences)),
        }
    systems = [{"dataset": key[0], "system": key[1], "n_incidents": len(value),
                "n_queries": sum(len(keys) for keys in value.values())}
               for key, value in sorted(clusters.items())]
    if system_breakdown:
        _add_system_breakdown(systems, clusters, lookup, runs, method, baseline)
    return {
        "schema_version": 1,
        "aggregation": "equal system weights; query means within system; mean across matched runs",
        "summary_unit": "fraction", "difference_unit": "percentage_points",
        "runs": runs, "n_queries": len(expected),
        "systems": systems,
        "repeated_runs": run_summary,
        "paired_comparison": {"method": method, "baseline": baseline, "metrics": paired},
        "bootstrap": {
            "samples": bootstrap_samples, "confidence": confidence, "seed": seed,
            "unit": "incident within each fixed (dataset, system) stratum",
            "pairing": "same sampled incident multiplicities for both methods, all queries, and all runs",
            "interval": "percentile, linearly interpolated empirical quantiles",
            "runs_resampled": False,
            "interpretation": "Uncertainty over incidents conditional on the observed systems and runs; "
                              "not a CI over fresh stochastic runs or unseen systems.",
        },
        "scoring_policy": selected[0]["scoring_policy"],
        "warnings": (["Fewer than two runs: sample SD is unavailable."] if len(runs) < 2 else []) +
                    (["A system has fewer than two incidents; its bootstrap contribution cannot vary."]
                     if any(len(incidents) < 2 for incidents in clusters.values()) else []),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True,
                        help="scores.jsonl outputs; disjoint files may be combined")
    parser.add_argument("--method", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--system-breakdown", action="store_true",
                        help="show paired outcomes per system and the macro difference without it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        rows = [row for path in args.scores for row in load_rows(path)]
        output = analyze_rows(rows, method=args.method, baseline=args.baseline,
                              bootstrap_samples=args.bootstrap_samples,
                              confidence=args.confidence, seed=args.seed,
                              system_breakdown=args.system_breakdown)
        output["input_sha256"] = [{"path": str(path), "sha256": file_digest(path)} for path in args.scores]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
