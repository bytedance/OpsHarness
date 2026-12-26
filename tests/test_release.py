# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Exercise the public checkout and prepared configurations without any agents."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from evolve import score, stage
from scripts import prepare_data

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "openrca-bank": ("2021_01_01/metric/metric_container.csv",
                     "timestamp,cmdb_id,kpi_name,value\n1609459200,example,cpu,10\n"),
    "openrca-market": ("cloudbed-1/telemetry/2021_01_01/metric/metric_service.csv",
                       "timestamp,service,rr,sr,mrt,count\n1609459200,example,1,1,0.3,2\n"),
    "openrca-telecom": ("2021_01_01/metric/metric_service.csv",
                        "timestamp,cmdb_id,name,value\n1609459200000,example,cpu,10\n"),
}
for key in ("ob", "ss", "tt"):
    SAMPLES[f"rcaeval-{key}"] = ("RCAEval-Incident-007/metrics.json",
                                '{"example_cpu": [[1609459200, 1.0], [1609459201, 2.0]]}')


@pytest.mark.parametrize("system", SAMPLES)
def test_prepare_local_binding(system, tmp_path, monkeypatch):
    relative, contents = SAMPLES[system]
    data = tmp_path / "data"
    sample = data / relative
    sample.parent.mkdir(parents=True)
    sample.write_text(contents)
    (data / "query.csv").write_text("excluded-index")
    output = tmp_path / "configs/demo"
    args = prepare_data.parser().parse_args([
        "--dataset", system, "--data-root", str(data), "--name", "demo",
        "--output", str(output), "--sha256",
    ])
    result = prepare_data.prepare(args)
    assert result["active_dataset_changed"] is False
    manifest = json.loads((output / "data_manifest.json").read_text())
    assert [f["path"] for f in manifest["files"]] == [relative]
    assert manifest["files"][0]["sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()
    assert str(tmp_path) not in json.dumps(manifest)
    assert len(manifest["reference_notes"]) == 1
    reference = manifest["reference_notes"][0]
    note = ROOT / reference["path"]
    assert reference["sha256"] == hashlib.sha256(note.read_bytes()).hexdigest()
    assert note.read_text() in (output / "knowledge/L1/prepared_layout.md").read_text()
    if system.startswith("rcaeval-"):
        assert manifest["files"][0]["time_range_seconds"] == [1609459200, 1609459201]
    monkeypatch.setattr(score, "_PROJECT_ROOT", tmp_path)
    assert score.family_for("demo") == tuple(system.split("-"))
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        prepare_data.prepare(args)


def test_portable_bindings_and_skill_links():
    for example in sorted((ROOT / "examples/profiles").iterdir()):
        if example.is_dir():
            doc = yaml.safe_load((example / "dataset_profile.yaml").read_text())
            assert doc["dataset"]["path"].startswith("/path/to/")
            assert json.loads((example / "_config.json").read_text())["schema"]
    for skill in (ROOT / "skills").glob("*/SKILL.md"):
        linked = ROOT / ".agents/skills" / skill.parent.name
        assert linked.resolve() == skill.parent
        assert (linked / "SKILL.md").is_file()


def test_stage_has_verdict_module_without_evaluation_data(tmp_path):
    stage.copy_harness(ROOT, tmp_path, "demo")
    public = tmp_path / "evaluation"
    assert [f.name for f in public.iterdir()] == ["public_verdict.py"]
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "examples").exists()
    subprocess.run([sys.executable, "-I", "-c",
                    "import sys; sys.path.insert(0, '.'); from evolve import verification"],
                   cwd=tmp_path, check=True)


def test_global_install_respects_unrelated_files(tmp_path):
    home = tmp_path / ".codex/skills"
    home.mkdir(parents=True)
    old = home / "ops-harness-setup"
    old.write_text("preserve")
    other = home / "ops-harness-unrelated"
    other.write_text("local")
    env = dict(os.environ, HOME=str(tmp_path))
    command = ["bash", str(ROOT / "scripts/install.sh")]
    subprocess.run([*command, "codex", "--global"], env=env, check=True)
    installed = home / "ops-harness-diagnose"
    assert installed.is_symlink()
    subprocess.run([*command, "uninstall"], env=env, check=True)
    assert not installed.is_symlink()
    assert old.read_text() == "preserve" and other.read_text() == "local"


def test_tool_menu_matches_installed_methods():
    menu = (ROOT / "tools/MENU.md").read_text()
    installed = {card.parent.relative_to(ROOT / "tools").as_posix()
                 for card in (ROOT / "tools").glob("*/*/README.md")}
    listed = re.findall(r"\]\(([\w-]+/[\w-]+)/\)", menu)
    assert installed
    assert sorted(listed) == sorted(installed)


def test_readme_links_to_installed_skills():
    readme = (ROOT / "README.md").read_text()
    links = set(re.findall(r"\]\((skills/[\w-]+/SKILL\.md)\)", readme))
    installed = {p.relative_to(ROOT).as_posix() for p in (ROOT / "skills").glob("*/SKILL.md")}
    assert installed
    assert links == installed


def test_paper_table_matches_archived_observations():
    import csv

    data = ROOT / "results/revision/tables/main-all-methods"
    rows = {}
    with (data / "aggregate_statistics.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if (row["metric"], row["scope"], row["weighting"]) == ("A@1", "All", "Macro"):
                assert row["n"] == "5"
                rows.setdefault(row["method"], {})[row["model"]] = (
                    f"{float(row['mean']):.2f} ± {float(row['sd']):.2f}"
                )
    with (data / "across_model_means.csv").open(newline="") as f:
        averages = {r["method"]: f"{float(r['macro_mean']):.2f}"
                    for r in csv.DictReader(f) if r["metric"] == "A@1"}
    names = {"Full": "OpsHarness", "no-evolve": "OpsHarness (no-evolve)"}
    models = json.loads((ROOT / "configs/benchmarks/experiments.json").read_text())["reported_backbones"]
    readme = (ROOT / "README.md").read_text().replace("**", "")
    assert len(rows) == len(averages) == 9
    assert " | ".join(models) in readme
    for key, values in rows.items():
        cells = [names.get(key, key), *(values[m] for m in models), averages[key]]
        assert "| " + " | ".join(cells) + " |" in readme


def test_revision_check_without_utf8_mode(tmp_path):
    # A C locale on POSIX and the native code page on Windows both exercise
    # the packaged UTF-8 inputs without requiring a particular system locale.
    from importlib.metadata import PackageNotFoundError, version

    try:
        pinned = version("numpy") == "2.1.3" and version("scipy") == "1.15.3"
    except PackageNotFoundError:
        pinned = False
    if not pinned:
        pytest.skip("install results/revision/requirements.txt to rebuild the numerical tables")
    env = dict(os.environ, LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0")
    result = subprocess.run(
        [sys.executable, str(ROOT / "results/revision/reproduce.py"), "--check"],
        cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stdout + result.stderr
