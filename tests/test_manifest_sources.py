# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Audit the sources recorded in verification-bed selections."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from evaluation.audit_splits import turnover

EVAL = Path(__file__).resolve().parents[1] / "evaluation"
E01 = EVAL / "examples/verification_bed_manifest_e01.json"


@pytest.mark.parametrize("manifests", [[E01], [E01, E01]], ids=["single", "retry"])
def test_strict_audit_without_source_export(tmp_path, manifests):
    # All ten B members stay in history, but this snapshot puts source demo-13 in T.
    rows = json.loads((EVAL / "examples/selection_catalog.json").read_text(encoding="utf-8"))["records"]
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(rows[:17]), encoding="utf-8")
    subprocess.run([sys.executable, EVAL / "select_testbed.py", "--catalog", catalog,
                    "--output-dir", tmp_path], check=True)
    report = tmp_path / "report.json"
    result = subprocess.run([sys.executable, EVAL / "audit_splits.py", "--catalog", catalog,
                             "--evaluation-split", tmp_path / "testbed.json", "--manifests", *manifests,
                             "--strict", "--output", report])
    assert result.returncode == 1
    assert json.loads(report.read_text(encoding="utf-8"))["violations"] == [
        {"type": "manifest_source_test_leakage", "path": str(E01), "incident": ["SYNTHETIC", "demo", "demo-13"]}
    ]


@pytest.mark.parametrize("field,value", [
    ("evaluation_test_incident_ids", "demo-12"),
    ("evaluation_test_query_keys", ["SYNTHETIC", "demo", "demo-12", "other"]),
])
def test_source_in_recorded_test_set(tmp_path, field, value):
    manifest = json.loads(E01.read_text(encoding="utf-8"))
    manifest["parameters"][field].append(value)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert turnover([path])["issues"] == [
        {"type": "manifest_source_test_leakage", "path": str(path), "incident": ["SYNTHETIC", "demo", "demo-12"]}
    ]


def test_source_ids_are_scoped_to_dataset_and_system():
    rows = [dict(dataset=d, system=s, incident_id="demo-13", query_id="q")
            for d, s in [("other", "demo"), ("SYNTHETIC", "other")]]
    assert not turnover([E01], test_rows=rows)["issues"]
