# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Check the paired interval against direct query-level resampling."""
from collections import defaultdict
import random

import pytest

from evaluation.analyze_runs import analyze_rows, percentile
from evaluation.evaluate_predictions import METRICS


@pytest.mark.parametrize("seed", [0, 17])
def test_paired_bootstrap_preserves_query_and_system_weights(seed):
    # Incident sizes differ both within and between systems. All runs and both
    # methods must use the same draws, including repeated incidents.
    sizes = {"ob": [3, 1], "ss": [1, 2, 1]}
    rows = []
    differences = defaultdict(list)
    for system, counts in sizes.items():
        for incident, count in enumerate(counts):
            for query in range(count):
                for run in range(3):
                    offsets = (query + incident + run, 2 * query + incident - run)
                    scores = [tuple(int(offset % 4 <= k) for k in range(3))
                              for offset in offsets]
                    differences[system, incident].append(
                        tuple(a - b for a, b in zip(*scores)))
                    for name, values in zip(("candidate", "baseline"), scores):
                        rows.append(dict(dataset="rcaeval", system=system,
                                         incident_id=str(incident), query_id=str(query),
                                         method=name, run_id=str(run), schema_version=1,
                                         metrics=dict(zip(METRICS, values)), truth_digest="fixture",
                                         scoring_policy={"version": 1}))

    samples = 71
    rng = random.Random(seed)
    distribution = [[] for _ in METRICS]
    for _ in range(samples):
        system_means = []
        for system, counts in sizes.items():
            draw = rng.choices(range(len(counts)), k=len(counts))
            observations = [d for i in draw for d in differences[system, i]]
            system_means.append([sum(values) / len(observations)
                                 for values in zip(*observations)])
        for i, values in enumerate(zip(*system_means)):
            distribution[i].append(100 * sum(values) / len(sizes))

    actual = analyze_rows(rows, method="candidate", baseline="baseline",
                          bootstrap_samples=samples, confidence=0.8, seed=seed)
    for metric, values in zip(METRICS, distribution):
        assert actual["paired_comparison"]["metrics"][metric]["percentile_ci_pp"] == pytest.approx(
            [percentile(values, 0.1), percentile(values, 0.9)], abs=1e-12)


def _paired_rows(dataset, pairs):
    for query, (before, after) in enumerate(pairs):
        for run in ("1", "2"):
            for method, hit in (("baseline", before), ("candidate", after)):
                yield dict(dataset=dataset, system="shared", incident_id="i",
                           query_id=str(query), method=method, run_id=run, schema_version=1,
                           metrics={"A@1": hit, "A@3": 1, "A@5": 1}, truth_digest="fixture",
                           scoring_policy={"version": 1})


def test_system_breakdown_exposes_offsetting_changes_without_reweighting():
    # One gain on two queries offsets two losses on four queries.
    rows = list(_paired_rows("openrca", [(0, 1), (1, 1)]))
    rows.extend(_paired_rows("rcaeval", [(1, 0), (1, 0), (0, 0), (1, 1)]))
    options = dict(method="candidate", baseline="baseline", bootstrap_samples=11)
    original = analyze_rows(rows, **options)
    report = analyze_rows(rows[::-1], system_breakdown=True, **options)
    small, large = report["systems"]
    assert small["dataset"] == "openrca" and large["dataset"] == "rcaeval"
    small_metrics = small.pop("paired_metrics")
    large_metrics = large.pop("paired_metrics")
    assert report == original
    assert report["paired_comparison"]["metrics"]["A@1"]["mean_difference_pp"] == 0
    assert small_metrics["A@1"] == {
        "gained": 2, "lost": 0, "both_correct": 2, "both_incorrect": 0,
        "mean_difference_pp": 50, "without_system_pp": -50,
    }
    assert large_metrics["A@1"] == {
        "gained": 0, "lost": 4, "both_correct": 2, "both_incorrect": 2,
        "mean_difference_pp": -50, "without_system_pp": 50,
    }
    assert large_metrics["A@3"]["both_correct"] == 8
    assert small_metrics["A@5"]["mean_difference_pp"] == 0


def test_single_system_has_no_leave_one_out_estimate():
    rows = list(_paired_rows("openrca", [(0, 1), (1, 0)]))
    report = analyze_rows(rows, method="candidate", baseline="baseline",
                          bootstrap_samples=5, system_breakdown=True)
    metrics = report["systems"][0]["paired_metrics"]["A@1"]
    assert metrics["without_system_pp"] is None
    assert metrics["gained"] == metrics["lost"] == 2
