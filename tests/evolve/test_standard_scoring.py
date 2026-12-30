# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standardized field-point scoring (aligned with the TestOpsHarness framework).

evolve scores a diagnosis the same way the framework does: the final answer is the
standardized JSON (rank keys "1".."5"), ground truth is a unified ``root_causes`` list,
and ``Score = MatchedPoints / TotalPoints`` with bitmask-DP multi-fault assignment and
Top-1/3/5 prefix scoring. These tests exercise that ruler through ``evolve.score`` so the
vendored core and the adapter stay faithful.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evolve import score  # noqa: E402


def _answer(*roots: dict) -> str:
    """A diagnose final text whose answer block is the standardized rank-keyed JSON."""
    import json
    obj = {str(i): r for i, r in enumerate(roots, 1)}
    return "## RCA Report\nFinal answer:\n```json\n" + json.dumps(obj) + "\n```\n"


def _root(component="", reason="", time=""):
    return {"root cause occurrence datetime": time,
            "root cause component": component, "root cause reason": reason}


# --------------------------------------------------------------------------- #
# Top-K prefix scoring
# --------------------------------------------------------------------------- #
def test_topk_truth_at_rank_two():
    text = _answer(_root("adservice-0", "container CPU load"),
                   _root("frontend-0", "container memory load"))
    truth = [{"root cause component": "frontend-0",
              "root cause reason": "container memory load"}]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["Top1Correct"] is False          # #1 is adservice-0, wrong
    assert sc["Top3Correct"] is True           # frontend-0 is at rank 2
    assert sc["Top5Correct"] is True
    assert sc["Score"] == 1.0                  # full set (<=5) covers it


def test_top1_correct_when_first_is_right():
    text = _answer(_root("frontend-0", "container memory load"))
    truth = [{"root cause component": "frontend-0",
              "root cause reason": "container memory load"}]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["Top1Correct"] is True and sc["Correct"] is True


# --------------------------------------------------------------------------- #
# Multi-fault optimal assignment ("candidate element coverage")
# --------------------------------------------------------------------------- #
def test_multifault_assignment_covers_distinct_gt():
    text = _answer(_root("frontend-0", "container memory load"),
                   _root("adservice-0", "container CPU load"))
    truth = [
        {"root cause component": "adservice-0", "root cause reason": "container CPU load"},
        {"root cause component": "frontend-0", "root cause reason": "container memory load"},
    ]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["TotalPoints"] == 4              # 2 roots x (component+reason)
    assert sc["MatchedPoints"] == 4            # both covered, cross-assigned
    assert sc["Score"] == 1.0 and sc["Correct"] is True


def test_multifault_partial_when_one_missing():
    text = _answer(_root("adservice-0", "container CPU load"))
    truth = [
        {"root cause component": "adservice-0", "root cause reason": "container CPU load"},
        {"root cause component": "frontend-0", "root cause reason": "container memory load"},
    ]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["Partial"] is True and sc["Correct"] is False
    assert sc["MatchedPoints"] == 2 and sc["TotalPoints"] == 4
    assert sc["Score"] == 0.5


# --------------------------------------------------------------------------- #
# Component canonicalization: set overlap, replica + -grpc stripping
# --------------------------------------------------------------------------- #
def test_component_replica_suffix_overlap():
    text = _answer(_root("cartservice", "container CPU load"))
    truth = [{"root cause component": "cartservice-0",
              "root cause reason": "container CPU load"}]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["Correct"] is True               # cartservice == cartservice-0 (service replica)


def test_component_grpc_suffix_overlap():
    text = _answer(_root("adservice-grpc", "container CPU load"))
    truth = [{"root cause component": "adservice",
              "root cause reason": "container CPU load"}]
    sc = score.score_text(text, truth, "openrca-market")
    assert sc["Top1Correct"] is True


# --------------------------------------------------------------------------- #
# Reason normalization per family (rcaeval / rcabench)
# --------------------------------------------------------------------------- #
def test_rcaeval_reason_normalized_to_label():
    # agent wrote a near-synonym; rcaeval normalizer maps it to the canonical "cpu"
    text = _answer(_root("cartservice", "high CPU usage"))
    truth = [{"root cause component": "cartservice", "root cause reason": "cpu"}]
    sc = score.score_text(text, truth, "rcaeval-ob")
    assert sc["Correct"] is True


@pytest.mark.parametrize(("wording", "label"), [
    ("memory exhaustion", "mem"),
    ("OOM-like behavior", "mem"),
    ("socket connection failure", "socket"),
    ("I/O fault", "disk"),
    ("IO wait", "disk"),
    ("i o wait", "disk"),
    ("IOPS saturation", "disk"),
    ("iowait", "disk"),
])
def test_rcaeval_disk_io_is_a_term_not_a_substring(wording, label):
    sc = score.score_text(_answer(_root("cartservice", wording)),
                          [{"root cause component": "cartservice", "root cause reason": label}],
                          "rcaeval-ob")
    assert sc["prediction"]["reason"] == label
    assert sc["Top1Correct"]


def test_rcaeval_unknown_reason_does_not_abort_batch():
    from evaluation.evaluate_predictions import evaluate_rows

    cpu = _root("cartservice", "cpu")
    unknown = _root("cartservice", "connection failure")
    truths = []
    predictions = []
    for query_id, root in (("q1", unknown), ("q2", cpu)):
        key = dict(dataset="rcaeval", system="ob", incident_id="case", query_id=query_id)
        truths.append({**key, "root_causes": [cpu]})
        predictions.append({**key, "method": "agent", "run_id": "1", "status": "ok",
                            "answer": {"1": root}})

    result = evaluate_rows(truths, predictions, methods=["agent"], runs=["1"])
    assert [row["metrics"] for row in result["scores"]] == [
        {"A@1": 0, "A@3": 0, "A@5": 0},
        {"A@1": 1, "A@3": 1, "A@5": 1},
    ]


@pytest.mark.parametrize(("rank", "expected"), [
    (2, (False, True, True)),
    (4, (False, False, True)),
])
def test_rcaeval_unknown_reasons_keep_their_rank(rank, expected):
    unknown = _root("cartservice", "connection failure")
    cpu = _root("cartservice", "cpu")
    result = score.score_text(_answer(*([unknown] * (rank - 1)), cpu), [cpu], "rcaeval-ob")
    assert tuple(result[f"Top{k}Correct"] for k in (1, 3, 5)) == expected


def test_rcabench_reason_normalized_to_label():
    text = _answer(_root("checkoutservice", "pod was killed"))
    truth = [{"root cause component": "checkoutservice", "root cause reason": "pod-kill"}]
    sc = score.score_text(text, truth, "rcabench-anonymized")
    assert sc["Correct"] is True


# --------------------------------------------------------------------------- #
# Time tolerance
# --------------------------------------------------------------------------- #
def test_time_within_default_tolerance():
    text = _answer(_root("os_021", "CPU fault", "2021-03-04 14:57:30"))
    truth = [{"root cause occurrence datetime": "2021-03-04 14:57:00",
              "root cause component": None, "root cause reason": None}]
    sc = score.score_text(text, truth, "openrca-telecom-telemetry",
                          time_tolerance_minutes=1)
    assert sc["TotalPoints"] == 1 and sc["Correct"] is True   # only time asked, within 1m


def test_time_outside_tolerance_wrong():
    text = _answer(_root("os_021", "CPU fault", "2021-03-04 15:10:00"))
    truth = [{"root cause occurrence datetime": "2021-03-04 14:57:00",
              "root cause component": None, "root cause reason": None}]
    sc = score.score_text(text, truth, "openrca-telecom-telemetry",
                          time_tolerance_minutes=1)
    assert sc["Correct"] is False


def test_per_root_time_tolerance_honored():
    text = _answer(_root("os_021", "CPU fault", "2021-03-04 14:59:30"))
    truth = [{"root cause occurrence datetime": "2021-03-04 14:57:00",
              "root cause component": None, "root cause reason": None,
              "time_tolerance_minutes": 5}]          # row widens the window to 5 min
    sc = score.score_text(text, truth, "openrca-telecom-telemetry")
    assert sc["Correct"] is True


# --------------------------------------------------------------------------- #
# Query-aware: a null GT axis is not scored
# --------------------------------------------------------------------------- #
def test_reason_only_query_ignores_component():
    text = _answer(_root("os_021", "CPU fault"))   # component present but not asked
    truth = [{"root cause component": None, "root cause reason": "CPU fault"}]
    sc = score.score_text(text, truth, "openrca-telecom-telemetry")
    assert sc["TotalPoints"] == 1                   # only reason is a scoring field
    assert sc["Correct"] is True


# --------------------------------------------------------------------------- #
# Reason-family merge variant (network reasons -> "network issue")
# --------------------------------------------------------------------------- #
def test_merge_families_loosens_network_reason():
    text = _answer(_root("adservice-0", "container network latency"))
    truth = [{"root cause component": "adservice-0",
              "root cause reason": "container packet loss"}]
    plain = score.score_text(text, truth, "openrca-market", merge=False)
    merged = score.score_text(text, truth, "openrca-market", merge=True)
    assert plain["Correct"] is False               # latency != packet loss
    assert merged["Correct"] is True               # both -> "network issue"


# --------------------------------------------------------------------------- #
# Prediction parsing robustness
# --------------------------------------------------------------------------- #
def test_parse_prefers_final_fenced_block_and_drops_placeholders():
    text = (
        "Earlier draft:\n```json\n{\"1\": {\"root cause component\": "
        "\"most_likely_component_name\", \"root cause reason\": \"reason\"}}\n```\n"
        "Final:\n```json\n{\"1\": {\"root cause occurrence datetime\": \"\", "
        "\"root cause component\": \"shippingservice-1\", "
        "\"root cause reason\": \"container read I/O load\"}}\n```\n")
    pred = score.parse_prediction(text, "openrca-market")
    assert pred["candidates"] and pred["candidates"][0] == "shippingservice-1"
    assert pred["reason"] == "container read I/O load"


def test_unparseable_text_yields_empty_prediction():
    pred = score.parse_prediction("no structured answer here", "openrca-market")
    assert pred["root_causes"] == [] and pred["parsed"] is False
