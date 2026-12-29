# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Trajectories and the sidecars written beside them are UTF-8 JSON."""
import json
import subprocess
import sys
from pathlib import Path

from evolve import evaluate

ROOT = Path(__file__).resolve().parents[2]


def test_read_persisted_unicode_trajectory_and_label(tmp_path):
    path = tmp_path / "trajectory.json"
    payload = {"command_args": "延迟诊断", "notes": "café"}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    evaluate.write_label(path, payload)
    # The test must catch implicit locale decoding even on UTF-8 developers' machines.
    subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "-c",
         "import sys; from evolve import evaluate; p=sys.argv[1];"
         "assert evaluate.load_trajectory(p) == evaluate.load_label(p) == "
         + ascii(payload), str(path)], cwd=ROOT, check=True,
    )
