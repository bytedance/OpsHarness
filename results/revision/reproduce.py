#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Rebuild revision numerical tables, or check a fresh rebuild without changing them."""
from pathlib import Path
import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_runtime():
    require((3, 11) <= sys.version_info[:2] <= (3, 13),
            'Numerical reproduction uses Python 3.11 through 3.13')
    expected = {'numpy': '2.1.3', 'scipy': '1.15.3'}
    for package, required_version in expected.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = 'not installed'
        require(installed == required_version,
                f'{package}=={required_version} is required for numerical reproduction '
                f'(found {installed}). Install results/revision/requirements.txt '
                'with this Python interpreter before running the check.')


def check_input_hashes():
    for name, source in [('multi_run', 'main exp multi run.md'),
                         ('fault_family_disjoint', 'fault-family-disjoint multi run.md'),
                         ('full_cost', 'full cost.md')]:
        context = json.loads((ROOT / 'input' / f'{name}_analysis_context.json').read_text(encoding='utf-8'))
        require(context['source_sha256'] == digest(ROOT / 'input' / source),
                f'Input/context hash mismatch: {source}')
    context = json.loads((ROOT / 'input/new_baselines_analysis_context.json').read_text(encoding='utf-8'))
    require(all(digest(ROOT / 'input' / name) == value
                for name, value in context['source_sha256'].items()),
            'Main/new-baseline input hashes differ from their protocol context')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def same(left, right):
    """Accept only roundoff-sized numeric differences across supported libraries."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    if left == right:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-10)
    except (TypeError, ValueError):
        if isinstance(left, str) and isinstance(right, str):
            try:
                return same(json.loads(left), json.loads(right))
            except (ValueError, TypeError):
                pass
        return False


def validate_results(main, family, cost):
    require(main['counts']['all_values'] == 3240 and not main['issues'],
            'Main-study coverage or metric consistency failed')
    require(family['counts']['scalars'] == 288 and not family['counts']['invalid_arrays'],
            'Family-disjoint coverage or metric consistency failed')
    # Check both portable CSV exports against the actual parser inputs. Source-line
    # metadata intentionally refers to original vs normalized exports, respectively.
    for supplied, rebuilt, fields in [
        ('main-and-history-run-values.csv', 'main-all-methods/raw_run_values.csv',
         ['model', 'method', 'system', 'metric', 'run_index', 'denominator', 'raw_value', 'value']),
        ('family-run-values.csv', 'family-disjoint/raw_run_values.csv',
         ['model', 'method', 'dataset', 'fold', 'run_id', 'denominator', 'count', 'score']),
    ]:
        def project(path):
            return sorted([{key: row[key] for key in fields} for row in read_csv(path)],
                          key=lambda row: tuple(row[key] for key in fields[:5]))
        require(same(project(ROOT / 'input' / supplied), project(ROOT / 'tables' / rebuilt)),
                f'CSV export does not match normalized source: {supplied}')
    expected = {
        'GPT-5.5': (64.41, 3.33), 'Claude Sonnet 4.6': (53.48, 2.65),
        'GLM-5.2': (63.05, 2.56), 'DeepSeek-V4': (50.51, 2.50),
    }
    for row in main['aggregates']:
        if row['method'] == 'Full' and row['metric'] == 'A@1' and row['weighting'] == 'Macro':
            require((round(row['mean'], 2), round(row['sd'], 2)) == expected[row['model']],
                    f"Revised main result mismatch: {row['model']}")
    primary = [row for row in main['full_comparisons']
               if row['metric'] == 'A@1' and row['weighting'] == 'Macro' and row['new_baseline']]
    require(len(primary) == 12 and all(row['paired_t_p_holm_new_primary_12'] < .05 for row in primary),
            'Revised twelve-comparison Holm result mismatch')
    for row in family['across_backbone_means']:
        if row['method'] == 'Full' and row['weighting'] == 'Query-pooled':
            require(round(row['mean'], 2) == {'OpenRCA': 45.07, 'RCAEval': 60.74}[row['dataset']],
                    'Revised family-disjoint result mismatch')
    totals = cost['totals']
    require(round(totals['tokens_per_unit']/1000, 1) == 373.8 and
            round(totals['amortized_stage_seconds_per_unit'], 1) == 397.3 and
            round(totals['mean_settled_usd_per_unit'], 4) == .7552,
            'Revised lifecycle-cost result mismatch')


def rebuild():
    check_input_hashes()
    sys.path.insert(0, str(ROOT / 'code'))
    import analyze_main_multirun as original
    import analyze_new_baselines as history
    import analyze_fault_family_disjoint as family
    import analyze_full_cost as cost
    import derive_additional_tables as additional
    original.analyze(ROOT / 'input/main exp multi run.md', ROOT / 'tables/main-original-methods')
    main = history.analyze(ROOT / 'input/main exp multi run.md', ROOT / 'input/new baselines multi run.md',
                           ROOT / 'tables/main-all-methods', ROOT / 'input/new_baselines_analysis_context.json')
    family_result, cost_result = family.run(), cost.run()
    additional.run()
    validate_results(main, family_result, cost_result)
    print('PASS: 3,240 main-study values, 288 family-study values, and revised result checks.')
    print('Tables regenerated. No model/API calls were made.')


def check():
    for line in (ROOT / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        require(digest(ROOT / name) == expected, f'Package checksum mismatch: {name}')
    with tempfile.TemporaryDirectory(prefix='opsharness-numerical-check-') as temporary:
        copy = Path(temporary) / 'revision'
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', 'tables'))
        (copy / 'tables').mkdir()
        for folder in (ROOT / 'tables').iterdir():
            if folder.is_dir():
                (copy / 'tables' / folder.name).mkdir()
        subprocess.run([sys.executable, str(copy / 'reproduce.py')], check=True)
        expected = {p.relative_to(ROOT / 'tables') for p in (ROOT / 'tables').rglob('*') if p.is_file() and p.name != '.DS_Store'}
        actual = {p.relative_to(copy / 'tables') for p in (copy / 'tables').rglob('*') if p.is_file() and p.name != '.DS_Store'}
        require(expected == actual, 'Rebuild produced a different table file inventory')
        for name in sorted(expected):
            left, right = ROOT / 'tables' / name, copy / 'tables' / name
            if left.read_bytes() == right.read_bytes():
                continue
            if name.suffix == '.json':
                equal = same(json.loads(left.read_text(encoding='utf-8')), json.loads(right.read_text(encoding='utf-8')))
            elif name.suffix == '.csv':
                equal = same(read_csv(left), read_csv(right))
            else:
                equal = False
            require(equal, f'Rebuilt output differs: {name}')
    print(f'PASS: package checksums and fresh reproduction of {len(expected)} table files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify checksums and compare a temporary rebuild')
    args = parser.parse_args()
    try:
        check_runtime()
        check() if args.check else rebuild()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
