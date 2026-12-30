# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import json

import pytest

from baselines.run import _prediction
from evaluation.evaluate_predictions import evaluate_rows


CPU = {"root cause component": "cartservice", "root cause reason": "cpu"}
UNKNOWN = {"root cause component": "cartservice", "root cause reason": "connection failure"}


@pytest.mark.parametrize(("candidates", "expected"), [
    ([CPU, {}], (1, 1, 1)),
    ([{}, CPU], (0, 1, 1)),
    ([UNKNOWN, CPU], (0, 1, 1)),
    ([{}, UNKNOWN, {}, CPU], (0, 0, 1)),
    ([CPU], (1, 1, 1)),
    ([UNKNOWN], (0, 0, 0)),
])
def test_baseline_preserves_rank_slots(candidates, expected):
    task = dict(dataset="rcaeval", system="ob", incident_id="case", query_id="q1")
    text = json.dumps({str(i): root for i, root in enumerate(candidates, 1)})
    row = _prediction(task, {"status": "ok", "text": text},
                      {"method": "baseline", "run_id": "1"})
    assert row["status"] == "ok"
    assert len(row["root_causes"]) == len(candidates)
    for root, original in zip(row["root_causes"], candidates):
        if not original:
            assert not any(root.values())
    result = evaluate_rows([{**task, "root_causes": [CPU]}], [row],
                           methods=["baseline"], runs=["1"])
    assert tuple(result["scores"][0]["metrics"][f"A@{k}"] for k in (1, 3, 5)) == expected


@pytest.mark.parametrize("answer", ['{"1": {}}', '{"1": {}, "2": {}}',
                                     "no structured answer"])
def test_baseline_rejects_predictions_without_canonical_content(answer):
    task = dict(dataset="rcaeval", system="ob", incident_id="case", query_id="q1")
    row = _prediction(task, {"status": "ok", "text": answer},
                      {"method": "baseline", "run_id": "1"})
    assert row["status"] == "invalid_output"
    assert "root_causes" not in row
    result = evaluate_rows([{**task, "root_causes": [CPU]}], [row],
                           methods=["baseline"], runs=["1"])
    assert result["scores"][0]["metrics"] == {"A@1": 0, "A@3": 0, "A@5": 0}
