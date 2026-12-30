# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""The two evolve gates: evolver's strictly-better vs verifier's non-regression.

Both gate on the aligned headline metric **Top-1 accuracy** (the agent's #1 answer), with
mean tokens as the cost axis. **Avg Score** is reported separately.
"""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.public_verdict import public_verdict  # noqa: E402
from evolve import evaluate, run  # noqa: E402
from evolve.verification import _metrics  # noqa: E402


def agg(top1_acc, avg_score, tokens):
    return {"top1_accuracy": top1_acc, "avg_score": avg_score,
            "accuracy": top1_acc, "mean_total_tokens": tokens,
            "mean_duration_ms": 1000.0}


def test_strict_improvement_passes_both_gates():
    c = evaluate.compare_batches(agg(0.5, 0.6, 100_000), agg(0.75, 0.8, 95_000))
    assert c["strictly_better"] is True and c["pass"] is True
    assert c["non_regression"] is True


def test_flat_result_is_non_regression_but_not_strictly_better():
    # verifier accepts (testbed may legitimately stay flat); evolver must keep going
    c = evaluate.compare_batches(agg(0.6, 0.7, 100_000), agg(0.6, 0.7, 101_000))
    assert c["non_regression"] is True
    assert c["strictly_better"] is False


def test_avg_score_gain_alone_is_not_strictly_better():
    c = evaluate.compare_batches(agg(0.6, 0.6, 100_000), agg(0.6, 0.72, 100_000))
    assert c["non_regression"] is True
    assert c["strictly_better"] is False


def test_token_reduction_at_equal_accuracy_is_strictly_better():
    # Top-1 accuracy flat but Avg Score up (better ranking / partial coverage) + cheaper
    c = evaluate.compare_batches(agg(0.6, 0.6, 100_000), agg(0.6, 0.72, 99_000))
    assert c["strictly_better"] is True


def test_accuracy_regression_fails_both_gates():
    c = evaluate.compare_batches(agg(0.8, 0.8, 100_000), agg(0.6, 0.7, 50_000))
    assert c["accuracy_not_regressed"] is False
    assert c["non_regression"] is False and c["strictly_better"] is False


def test_cost_blowup_blocks_both_gates_even_with_accuracy_gain():
    c = evaluate.compare_batches(agg(0.5, 0.5, 100_000), agg(0.9, 0.9, 140_000))
    assert c["cost_not_increased"] is False
    assert c["non_regression"] is False
    assert c["strictly_better"] is False


def test_small_cost_drift_within_5pct_tolerated():
    c = evaluate.compare_batches(agg(0.5, 0.5, 100_000), agg(0.7, 0.7, 104_000))
    assert c["cost_not_increased"] is True and c["strictly_better"] is True


@pytest.mark.parametrize("rollup", [_metrics, evaluate.aggregate])
@pytest.mark.parametrize("n, baseline, limit", [
    (10, 10_040, 10_542),
    (3, 3_020, 3_171),
    (30, 30_940, 32_487),
    (3, 11, 14),                    # one extra token per case
    (300, 300_000, 315_000),         # two decimal places can hide one token
    (10, 10**17, 105 * 10**15),      # adjacent totals can share a float
])
def test_inclusive_token_limit(rollup, n, baseline, limit):
    def batch(total, hits):
        q, r = divmod(total, n)
        return rollup([
            {"score": dict(status="ok", dataset="demo", subset="", Top1Correct=i < hits,
                           Correct=i < hits, Partial=False, Score=int(i < hits)),
             "cost": {"total_tokens": q + (i < r)}}
            for i in range(n)
        ])

    before = batch(baseline, n // 2)
    for total in (limit - 1, limit, limit + 1):
        after = batch(total, n // 2 + 1)
        gate = evaluate.compare_batches(before, after)
        verdict = public_verdict(before, after, 1)
        expected = total <= limit
        assert (gate["strictly_better"], verdict["non_regression"]) == (expected, expected)
        if rollup is evaluate.aggregate:
            assert after["mean_total_tokens"] == total / n
            assert after["summary"][0]["Avg Tokens"] == round(total / n, 2)


def test_cost_reduction_with_identical_float_means():
    before = _metrics([{"score": {"Top1Correct": 1}, "cost": {"total_tokens": 10**17}}])
    after = _metrics([{"score": {"Top1Correct": 1}, "cost": {"total_tokens": 10**17 - 1}}])
    assert before["mean_total_tokens"] == after["mean_total_tokens"]
    gate = evaluate.compare_batches(before, after)
    assert gate["tokens"]["improved"] and gate["strictly_better"]


def test_mean_only_boundary_has_no_extra_tolerance():
    before = agg(0.5, 0.5, 1004)
    after = agg(0.6, 0.6, 1054.2)
    assert evaluate.compare_batches(before, after)["strictly_better"]
    after["mean_total_tokens"] = math.nextafter(1054.2, math.inf)
    assert not evaluate.compare_batches(before, after)["cost_not_increased"]


def test_identical_means_with_only_one_count_are_not_a_cost_gain():
    before = agg(0.5, 0.5, 3020 / 3)
    after = dict(before, n_scored=3)
    for left, right in ((before, after), (after, before)):
        gate = evaluate.compare_batches(left, right)
        assert gate["non_regression"] and not gate["strictly_better"]


def test_tied_accuracy_and_cost_only_pass_non_regression():
    before = agg(0.5, 0.5, 1004)
    gate = evaluate.compare_batches(before, before)
    assert gate["non_regression"] and not gate["strictly_better"]
    after = agg(math.nextafter(0.5, 0), 0.6, 1003)
    assert not evaluate.compare_batches(before, after)["non_regression"]


def _compare_cli(tmp_path, before, after):
    left, right = tmp_path / "before.json", tmp_path / "after.json"
    left.write_text(json.dumps(before), encoding="utf-8")
    right.write_text(json.dumps(after), encoding="utf-8")
    return run.main(["--dataset", "demo", "compare", "--before", str(left), "--after", str(right)])


def test_compare_does_not_reward_a_missing_label(tmp_path, capsys):
    paths = [tmp_path / name for name in ("hit.json", "miss.json")]
    for p in paths:
        p.write_text("{}", encoding="utf-8")
    for p, hit in zip(paths, [True, False]):
        score = dict(status="ok", dataset="demo", subset="", Top1Correct=hit,
                     Correct=hit, Partial=False, Score=int(hit))
        evaluate.write_label(p, {"score": score, "cost": {"total_tokens": 1000}})
    before = run.cmd_aggregate(paths, None, None, "demo")
    evaluate.label_path_for(paths[1]).unlink()
    after = run.cmd_aggregate(paths, None, None, "demo")
    assert before["aggregate"]["top1_accuracy"] == 0.5
    assert after["aggregate"]["top1_accuracy"] == 1
    assert _compare_cli(tmp_path, before, after) == 2
    result = capsys.readouterr()
    assert "unlabeled" in result.err and not result.out


@pytest.mark.parametrize("flag", ["missing_baseline", "stale_baseline"])
def test_compare_checks_baseline_inventory(tmp_path, capsys, flag):
    before = {"baseline_aggregate": agg(0.5, 0.5, 1000), flag: ["case-1"]}
    assert _compare_cli(tmp_path, before, agg(1, 1, 1000)) == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("counts", [dict(n_labels=3, n_scored=2), dict(n_scored=1)])
def test_compare_rejects_inconsistent_counts(tmp_path, counts):
    before = {"n_cases": 2, "baseline_aggregate": dict(agg(0.5, 0.5, 1000), n_scored=2)}
    assert _compare_cli(tmp_path, before, dict(agg(1, 1, 1000), **counts)) == 2


def test_compare_accepts_complete_and_legacy_inputs(tmp_path, capsys):
    left, right = agg(0.5, 0.5, 1000), agg(1, 1, 1000)
    baseline = {"baseline_aggregate": dict(left, n_scored=2), "n_cases": 2,
                "stale_baseline": [], "missing_baseline": []}
    complete = {"aggregate": dict(right, n_scored=2), "n_labeled": 2, "unlabeled": []}
    for a, b in [(baseline, complete), (left, right), (left, complete)]:
        assert _compare_cli(tmp_path, a, b) == 0
        assert '"strictly_better": true' in capsys.readouterr().out
