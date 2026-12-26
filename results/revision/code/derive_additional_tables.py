# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Derive descriptive component and history-size tables from reported means."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / 'input' / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    path = ROOT / 'tables' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    ablations = read('ablation-reported-means.csv')
    values = {}
    for row in ablations:
        key = row['variant'], row['benchmark']
        if key in values:
            raise ValueError(f'Duplicate ablation cell: {key}')
        values[key] = float(row['a1_mean_pct'])
    variants = list(dict.fromkeys(row['variant'] for row in ablations))
    if set(values) != {(variant, dataset) for variant in variants
                       for dataset in ('OpenRCA', 'RCAEval')}:
        raise ValueError('Each ablation variant needs both benchmark means')
    full = sum(values['full', dataset] for dataset in ('OpenRCA', 'RCAEval')) / 2
    output = []
    for variant in variants:
        mean = sum(values[variant, dataset] for dataset in ('OpenRCA', 'RCAEval')) / 2
        output.append(dict(variant=variant, OpenRCA_a1_pct=values[variant, 'OpenRCA'],
                           RCAEval_a1_pct=values[variant, 'RCAEval'],
                           benchmark_equal_mean_pct=mean, Full_minus_variant_pp=full-mean))
    write('ablations/benchmark-and-mean.csv', output)

    samples = read('sample-efficiency-reported.csv')
    output = []
    for dataset in ('OpenRCA', 'RCAEval'):
        rows = [row for row in samples if row['benchmark'] == dataset]
        # Preserve the benchmark-specific size units; do not pool these curves.
        base, last = float(rows[0]['a1_pct']), float(rows[-1]['a1_pct'])
        for row in rows:
            gain = float(row['a1_pct']) - base
            output.append(row | dict(net_gain_pp=gain,
                                     fraction_of_final_observed_gain=gain/(last-base)))
    write('sample-efficiency/benchmark-specific-curves.csv', output)


if __name__ == '__main__':
    run()
