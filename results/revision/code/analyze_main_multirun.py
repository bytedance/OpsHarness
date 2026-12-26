#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Audit and summarize the author's five-run Markdown export without changing it.

All inferential outputs are conditional on correct measurement, independent runs,
and the stated alignment/distribution assumptions. Invalid inputs are retained and
flagged, never silently repaired or excluded. No incident-level observations are
invented. Requires numpy, scipy and matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

MODELS = ['GPT-5.5', 'Claude Sonnet 4.6', 'GLM-5.2', 'DeepSeek-V4']
METHODS = ['RCA-Agent', 'mABC', 'Direct', 'ICL', 'no-evolve', 'Full']
SYSTEMS = ['Tel', 'Bank', 'Mkt', 'OB', 'SS', 'TT']
METRICS = ['A@1', 'A@3', 'Avg']
DENOMINATORS = [11, 28, 30, 18, 18, 18]


def canonical(label):
    if label == 'OpsHarness':
        return 'Full'
    if label == 'OpsHarness (no-evolve)':
        return 'no-evolve'
    if '(Direct)' in label:
        return 'Direct'
    if '(ICL)' in label:
        return 'ICL'
    return label


def parse(path):
    records, reported, extra_columns = {}, {}, []
    section = model = None
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if line.startswith('## '):
            section = line[3:].strip()
        elif line.startswith('### '):
            model = line[4:].strip()
        elif line.startswith('|'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if cells[0] == 'Framework' or re.fullmatch(r'[- :]+', cells[0]):
                continue
            method = canonical(cells[0])
            assert model in MODELS and method in METHODS, (line_no, cells[0])
            if section == 'raw count' or (section is None and cells[1].startswith('[')):
                assert len(cells) in (19,20), (line_no,len(cells))
                for i, cell in enumerate(cells[1:19]):
                    match = re.fullmatch(r'\[([^]]+)\](?:/(\d+))?', cell)
                    assert match, (line_no, cell)
                    raw = np.array([float(x) for x in match[1].split(',')])
                    assert len(raw) == 5 and np.all(np.isfinite(raw))
                    system, metric = SYSTEMS[i // 3], METRICS[i % 3]
                    denominator = int(match[2]) if match[2] else None
                    if metric != 'Avg':
                        assert denominator == DENOMINATORS[i // 3]
                        assert np.all(raw == np.floor(raw))
                    else:
                        assert denominator is None
                    key = (model, method, system, metric)
                    assert key not in records
                    records[key] = dict(raw=raw.tolist(), values=(raw / denominator * 100 if denominator else raw).tolist(), denominator=denominator, line=line_no, original_method=cells[0])
                if len(cells) == 20 and cells[19]:
                    assert re.fullmatch(r'\[[\d.,\s-]+\]',cells[19])
                    values=json.loads(cells[19])
                    assert len(values)==5 and all(math.isfinite(v) for v in values)
                    extra_columns.append(dict(model=model,method=method,source_line=line_no,values=values,
                                              interpretation='unlabeled_column_excluded_from_primary_statistics'))
            elif section == 'mean±SD':
                assert len(cells) == 20
                for i, cell in enumerate(cells[1:]):
                    mean, sd = map(float, cell.split('±'))
                    system = SYSTEMS[i // 3] if i < 18 else 'Macro'
                    metric = METRICS[i % 3] if i < 18 else 'A@1'
                    key = (model, method, system, metric)
                    assert key not in reported
                    reported[key] = dict(mean=mean, sd=sd, line=line_no)
    assert len(records) == 432 and len(reported) in (0,456)
    return records, reported, extra_columns


def summary(values, alpha=.05):
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    margin = float(stats.t.ppf(1 - alpha / 2, n - 1)) * se
    return dict(n=n, mean=mean, sd=sd, se=se, ci_low=mean-margin, ci_high=mean+margin, zero_observed_variance=(sd==0),
                median=float(np.median(x)), minimum=float(x.min()), maximum=float(x.max()),
                loo_mean_min=float(min(np.delete(x, i).mean() for i in range(n))),
                loo_mean_max=float(max(np.delete(x, i).mean() for i in range(n))))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    sorted_adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    adjusted = np.empty_like(p)
    adjusted[order] = sorted_adjusted
    return adjusted.tolist()


def exact_sign_flip(d):
    d = np.asarray(d, dtype=float)
    observed = abs(float(d.mean()))
    statistics = [abs(float(np.mean(d * signs))) for signs in itertools.product([-1, 1], repeat=len(d))]
    return sum(x >= observed - 1e-12 for x in statistics) / len(statistics)


def compare(x, y):
    x, y = np.asarray(x), np.asarray(y)
    d = x - y
    s = summary(d)
    if s['sd'] == 0:
        raise ValueError('Degenerate paired differences: do not report a zero-width inferential interval or p=0.')
    p = float(stats.ttest_rel(x, y).pvalue)
    nx, ny = len(x), len(y)
    vx, vy = float(x.var(ddof=1))/nx, float(y.var(ddof=1))/ny
    se = math.sqrt(vx + vy)
    df = (vx+vy)**2/(vx*vx/(nx-1)+vy*vy/(ny-1))
    half = float(stats.t.ppf(.975, df)) * se
    permutations = [summary(x - np.array(q)) for q in itertools.permutations(y)]
    boot=np.array(list(itertools.product(d,repeat=len(d)))).mean(axis=1)
    return dict(**s, values=d.tolist(), paired_t_p=p, exact_sign_flip_p=exact_sign_flip(d),
                wins=int(sum(d > 0)), ties=int(sum(d == 0)), losses=int(sum(d < 0)),
                welch_ci_low=s['mean']-half, welch_ci_high=s['mean']+half,
                welch_df=df, welch_p=float(stats.ttest_ind(x, y, equal_var=False).pvalue),
                run_only_percentile_bootstrap_low=float(np.quantile(boot,.025)),
                run_only_percentile_bootstrap_high=float(np.quantile(boot,.975)),
                pairing_ci_low_min=min(z['ci_low'] for z in permutations),
                pairing_ci_low_max=max(z['ci_low'] for z in permutations),
                pairing_ci_high_min=min(z['ci_high'] for z in permutations),
                pairing_ci_high_max=max(z['ci_high'] for z in permutations))


def write_csv(path, rows, empty_fields=None):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or empty_fields or ['status']
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def fmt(s, ci=True):
    return f"{s['mean']:.2f} ± {s['sd']:.2f}" + (f" [{s['ci_low']:.2f}, {s['ci_high']:.2f}]" if ci else '')


def analyze(source, out):
    out.mkdir(parents=True, exist_ok=True)
    records, reported, extra_columns = parse(source)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    context_path=source.parent/'multi_run_analysis_context.json'
    context=json.loads(context_path.read_text(encoding='utf-8')) if context_path.exists() else {}
    if context.get('source_sha256')!=source_hash:
        context={}
    redundant_confirmed=context.get('trailing_column_is_redundant') and context.get('exclude_trailing_column')
    alignment_confirmed=context.get('run_index_alignment_across_methods_and_systems_confirmed',False)
    if redundant_confirmed:
        for item in extra_columns:
            item['interpretation']='author_confirmed_redundant_excluded'
    issues, cell_stats, raw_rows = [], [], []
    cell_lookup = {}

    def issue(kind, model, method, system, run, **kw):
        issues.append(dict(kind=kind, model=model, method=method, system=system, run_index=run, **kw))

    for (model, method, system, metric), item in records.items():
        s = summary(item['values'])
        bad = any(v < 0 or v > 100 for v in item['values'])
        row = dict(model=model, method=method, system=system, metric=metric,
                   source_line=item['line'], denominator=item['denominator'], out_of_range=bad,
                   **s, values=item['values'])
        cell_stats.append(row)
        cell_lookup[(model, method, system, metric)] = row
        for r, (v, raw) in enumerate(zip(item['values'], item['raw']), 1):
            raw_rows.append(dict(model=model, method=method, system=system, metric=metric,
                                 run_index=r, raw_value=raw, denominator=item['denominator'], value=v, source_line=item['line'], original_method=item['original_method']))
            if v < 0 or v > 100:
                issue('count_out_of_bounds' if metric != 'Avg' else 'avg_out_of_bounds', model, method, system, r,
                      metric=metric, value=v, raw_value=raw, denominator=item['denominator'], source_line=item['line'])

    for model, method, system in itertools.product(MODELS, METHODS, SYSTEMS):
        a1 = records[model, method, system, 'A@1']['values']
        a3 = records[model, method, system, 'A@3']['values']
        avg = records[model, method, system, 'Avg']['values']
        line = records[model, method, system, 'A@1']['line']
        for r, (x, y, z) in enumerate(zip(a1, a3, avg), 1):
            if x > y + 1e-10:
                issue('A1_exceeds_A3', model, method, system, r, a1=x, a3=y, source_line=line)
            if y > z + .050000001:
                issue('Avg_below_A3_conditional_on_full_score', model, method, system, r, a3=y, avg=z, source_line=line)
            if x > z + .050000001:
                issue('Avg_below_A1_conditional_on_full_score', model, method, system, r, a1=x, avg=z, source_line=line)

    aggregates, lookup, run_rows = [], {}, []
    for model, method, metric in itertools.product(MODELS, METHODS, METRICS):
        array = np.array([records[model, method, s, metric]['values'] for s in SYSTEMS])
        for weighting, weights in [('Macro', np.ones(6)/6), ('Micro', np.array(DENOMINATORS)/sum(DENOMINATORS))]:
            values = np.average(array, axis=0, weights=weights)
            s = summary(values)
            # Simultaneous six-system t intervals, averaged with fixed weights.
            # Does not require index alignment or cross-system independence.
            marginal = [summary(a, alpha=.05/6) for a in array]
            s['alignment_free_bonf_low'] = float(np.dot(weights, [z['ci_low'] for z in marginal]))
            s['alignment_free_bonf_high'] = float(np.dot(weights, [z['ci_high'] for z in marginal]))
            s['future_run_pi_low'] = s['mean'] - float(stats.t.ppf(.975, 4))*s['sd']*math.sqrt(1+1/5)
            s['future_run_pi_high'] = s['mean'] + float(stats.t.ppf(.975, 4))*s['sd']*math.sqrt(1+1/5)
            resamples = np.array(list(itertools.product(values, repeat=5))).mean(axis=1)
            s['run_only_percentile_bootstrap_low'], s['run_only_percentile_bootstrap_high'] = map(float, np.quantile(resamples,[.025,.975]))
            row = dict(model=model, method=method, metric=metric, weighting=weighting,
                       out_of_range_source=bool(np.any((array < 0) | (array > 100))), **s, values=values.tolist())
            aggregates.append(row)
            lookup[model, method, metric, weighting] = row
            for r, value in enumerate(values, 1):
                run_rows.append(dict(model=model, method=method, metric=metric, weighting=weighting, run_index=r, value=value))

    discrepancies = []
    for key, old in reported.items():
        model, method, system, metric = key
        new = lookup[model, method, metric, 'Macro'] if system == 'Macro' else cell_lookup[key]
        discrepancies.append(dict(model=model, method=method, system=system, metric=metric,
                                  reported_mean=old['mean'], reported_sd=old['sd'], recalculated_mean=new['mean'], recalculated_sd=new['sd'],
                                  mean_mismatch=abs(old['mean']-new['mean']) > .050000001,
                                  sd_mismatch=abs(old['sd']-new['sd']) > .050000001, reported_line=old['line']))

    extra_audit=[]
    for item in ([] if redundant_confirmed else extra_columns):
        model,method=item['model'],item['method']
        for r,value in enumerate(item['values']):
            macro=lookup[model,method,'A@1','Macro']['values'][r]
            micro=lookup[model,method,'A@1','Micro']['values'][r]
            extra_audit.append(dict(model=model,method=method,run_index=r+1,source_line=item['source_line'],
                                   unlabeled_value=value,recomputed_macro_a1=macro,recomputed_micro_a1=micro,
                                   if_macro_a1_mismatch=abs(value-macro)>.050000001,
                                   if_micro_a1_mismatch=abs(value-micro)>.050000001))

    comparisons = []
    for model, baseline in itertools.product(MODELS, METHODS[:-1]):
        x = lookup[model, 'Full', 'A@1', 'Macro']['values']
        y = lookup[model, baseline, 'A@1', 'Macro']['values']
        c = dict(model=model, baseline=baseline, **compare(x, y))
        c['relative_gain_pct'] = c['mean']/np.mean(y)*100
        comparisons.append(c)
    for c, p, w in zip(comparisons, holm([c['paired_t_p'] for c in comparisons]), holm([c['welch_p'] for c in comparisons])):
        c['paired_t_holm20_p'] = p
        c['welch_holm20_p'] = w
    primary = [c for c in comparisons if c['baseline'] == 'no-evolve']
    for c, p in zip(primary, holm([c['paired_t_p'] for c in primary])):
        c['paired_t_holm4_no_evolve_p'] = p
        half = float(stats.t.ppf(1-.05/4/2, 4)) * c['se']
        c['bonf4_simultaneous_ci_low'] = c['mean']-half
        c['bonf4_simultaneous_ci_high'] = c['mean']+half

    system_comparisons = []
    for model, system in itertools.product(MODELS, SYSTEMS):
        x = records[model, 'Full', system, 'A@1']['values']
        y = records[model, 'no-evolve', system, 'A@1']['values']
        system_comparisons.append(dict(model=model, system=system, **compare(x,y)))
    for c,p in zip(system_comparisons, holm([c['paired_t_p'] for c in system_comparisons])):
        c['paired_t_holm24_p'] = p

    # Secondary endpoints: both A@3 and Avg, all 4x5 comparisons, one 40-test family.
    secondary=[]
    for metric,model,baseline in itertools.product(['A@3','Avg'],MODELS,METHODS[:-1]):
        x=lookup[model,'Full',metric,'Macro']['values'];y=lookup[model,baseline,metric,'Macro']['values']
        secondary.append(dict(metric=metric,model=model,baseline=baseline,**compare(x,y)))
    for c,p in zip(secondary,holm([c['paired_t_p'] for c in secondary])):
        c['paired_t_holm40_secondary_p']=p
    all_metric=[dict(metric='A@1',**c) for c in comparisons]+secondary
    for c,p in zip(all_metric,holm([c['paired_t_p'] for c in all_metric])):
        c['paired_t_holm60_all_metrics_p']=p

    dataset_summaries=[]
    for model,method,metric in itertools.product(MODELS,METHODS,METRICS):
        for dataset,systems in [('OpenRCA',SYSTEMS[:3]),('RCAEval',SYSTEMS[3:])]:
            values=np.mean([records[model,method,s,metric]['values'] for s in systems],axis=0)
            dataset_summaries.append(dict(model=model,method=method,metric=metric,dataset=dataset,
                                          **summary(values),values=values.tolist()))
    leave_one_system=[]
    for model,baseline in itertools.product(MODELS,METHODS[:-1]):
        for omitted in SYSTEMS:
            remain=[s for s in SYSTEMS if s!=omitted]
            values=np.mean([np.array(records[model,'Full',s,'A@1']['values'])-np.array(records[model,baseline,s,'A@1']['values']) for s in remain],axis=0)
            leave_one_system.append(dict(model=model,baseline=baseline,omitted_system=omitted,
                                         descriptive_mean_difference=float(values.mean()),values=values.tolist()))

    across_models = []
    for method, metric in itertools.product(METHODS, METRICS):
        across_models.append(dict(method=method, metric=metric,
                                  macro_mean=float(np.mean([lookup[m,method,metric,'Macro']['mean'] for m in MODELS])),
                                  micro_mean=float(np.mean([lookup[m,method,metric,'Micro']['mean'] for m in MODELS]))))
    counts = {name:0 for name in ['count_out_of_bounds','avg_out_of_bounds','A1_exceeds_A3',
               'Avg_below_A3_conditional_on_full_score','Avg_below_A1_conditional_on_full_score']}
    counts.update(Counter(i['kind'] for i in issues))
    counts.update(reported_cells=len(discrepancies), mismatch_cells=sum(d['mean_mismatch'] or d['sd_mismatch'] for d in discrepancies),
                  mean_mismatches=sum(d['mean_mismatch'] for d in discrepancies), sd_mismatches=sum(d['sd_mismatch'] for d in discrepancies),
                  zero_sd_cells=sum(c['sd'] == 0 for c in cell_stats),
                  excluded_redundant_arrays=len(extra_columns) if redundant_confirmed else 0,
                  excluded_redundant_values=5*len(extra_columns) if redundant_confirmed else 0,
                  unlabeled_arrays=0 if redundant_confirmed else len(extra_columns),unlabeled_values=len(extra_audit),
                  unlabeled_if_macro_a1_mismatches=sum(r['if_macro_a1_mismatch'] for r in extra_audit),
                  unlabeled_if_micro_a1_mismatches=sum(r['if_micro_a1_mismatch'] for r in extra_audit))
    status=('LABELED_METRIC_CONSISTENCY_FAILED' if issues else 'LABELED_METRIC_INVARIANTS_PASS')
    if extra_columns and not redundant_confirmed:status+='_UNLABELED_COLUMN_UNRESOLVED'
    if alignment_confirmed:status+='_AUTHOR_CONFIRMED_RUN_ALIGNMENT'
    payload = dict(status=status, source_path=source.name, source_sha256=source_hash,
                   author_confirmation='2026-11-05 corrected export: actual runs; five distinct repeats; setup/evolve reset for each run',
                   author_analysis_context=context,
                   inference_scope=('Author confirms aligned run indices across methods and systems; inference remains conditional on fixed test set, independent repetitions and distributional assumptions' if alignment_confirmed else 'Conditional on fixed test set, independent repetitions and valid run-index alignment; method pairing unverified'),
                   n_runs=5, denominators=dict(zip(SYSTEMS,DENOMINATORS)), counts=counts,
                   cells=cell_stats, aggregates=aggregates, comparisons=comparisons, system_comparisons=system_comparisons,
                   across_models=across_models, issues=issues, reported_audit=discrepancies,
                   extra_columns=extra_columns,unlabeled_column_audit=extra_audit,
                   secondary_metric_comparisons=secondary,all_metric_comparisons=all_metric,
                   dataset_summaries=dataset_summaries,leave_one_system_out=leave_one_system)
    (out/'analysis_results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for name, rows in [('raw_run_values',raw_rows), ('cell_statistics',cell_stats), ('aggregate_statistics',aggregates),
                       ('aggregate_run_values',run_rows), ('reported_vs_recomputed',discrepancies), ('audit_issues',issues),
                       ('a1_method_comparisons',comparisons), ('a1_system_comparisons',system_comparisons), ('across_model_means',across_models),
                       ('secondary_metric_comparisons',secondary),('all_metric_comparisons',all_metric),
                       ('dataset_summaries',dataset_summaries),('leave_one_system_out',leave_one_system)]:
        write_csv(out/f'{name}.csv', rows)
    if redundant_confirmed:
        write_csv(out/'excluded_redundant_column.csv',extra_columns)
    elif extra_columns:
        write_csv(out/'unlabeled_column_audit.csv',extra_audit)

    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument('--source',type=Path,default=root/'input/main exp multi run.md')
    parser.add_argument('--output',type=Path,default=root/'tables/main-original-methods')
    args=parser.parse_args()
    result=analyze(args.source,args.output)
    print(json.dumps(dict(status=result['status'], counts=result['counts'], output=str(args.output)),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
