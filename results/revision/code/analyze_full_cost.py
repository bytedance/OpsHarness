#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Audit reported full-lifecycle cost; do not synthesize calls, runs, or CIs."""
from pathlib import Path
from fractions import Fraction as F
import hashlib, json, re, csv

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'input/full cost.md'
OUT=ROOT/'tables/lifecycle-cost'
CONTEXT=SOURCE.parent/'full_cost_analysis_context.json'

def write_csv(path,rows):
    names=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)

def parse_source(text):
    def find(pattern):
        m=re.search(pattern,text);assert m,pattern
        return F(m[1])
    reported_tokens=find(r'full amortized token[^\n]*：([\d.]+)k')*1000
    reported_seconds=find(r'full amortized latency[^\n]*：([\d.]+)s')
    reported_usd=find(r'full amortized monetary[^\n]*：\$([\d.]+)')
    diag_tokens=find(r'诊断阶段 tokens/incident：([\d.]+)k')*1000
    diag_seconds=find(r'诊断延时：\s*([\d.]+)s')
    setup_tokens=find(r'一次setup：([\d.]+)M')*1000000
    setup_seconds=find(r'一次setup：[^\n]*and ([\d.]+)s')
    setup_frequency=1/find(r'setup频率：平均([\d.]+)次')
    evolve_tokens=find(r'evolve：\s*([\d.]+)M')*1000000
    evolve_seconds=find(r'evolve：[^\n]*and ([\d.]+)s')
    evolve_frequency=1/find(r'evolve频率：平均([\d.]+)次')
    verify_tokens=find(r'verify：\s*([\d.]+)M')*1000000
    verify_seconds=find(r'verify：[^\n]*and ([\d.]+)s')
    verify_frequency=find(r'verify频率：平均[\d.]+次诊断触发([\d.]+)次')/find(r'verify频率：平均([\d.]+)次')
    stages=[dict(stage=k,tokens=t,seconds=s,executions_per_unit=p) for k,t,s,p in [
        ('diagnosis',diag_tokens,diag_seconds,F(1)),('setup',setup_tokens,setup_seconds,setup_frequency),
        ('evolution',evolve_tokens,evolve_seconds,evolve_frequency),('verification',verify_tokens,verify_seconds,verify_frequency)]]
    money=[]
    for line in text.splitlines():
        if line.startswith('|') and '$' in line:
            cols=[x.strip().strip('*') for x in line.strip('|').split('|')]
            money.append(dict(backbone=cols[0],usd_per_unit=F(cols[1].replace('$',''))))
    assert len(money)==4
    return stages,money,dict(tokens=reported_tokens,seconds=reported_seconds,usd=reported_usd)

def compute(stages,money,reported):
    total_t=sum(x['tokens']*x['executions_per_unit'] for x in stages)
    total_s=sum(x['seconds']*x['executions_per_unit'] for x in stages)
    d=stages[0];maintenance_t=total_t-d['tokens'];maintenance_s=total_s-d['seconds']
    stage_rows=[]
    for x in stages:
        t=x['tokens']*x['executions_per_unit'];s=x['seconds']*x['executions_per_unit']
        stage_rows.append(dict(stage=x['stage'],tokens_per_execution=float(x['tokens']),seconds_per_execution=float(x['seconds']),executions_per_unit=float(x['executions_per_unit']),
            amortized_tokens=float(t),amortized_k_tokens=float(t/1000),token_share_pct=float(100*t/total_t),amortized_stage_seconds=float(s),stage_duration_share_pct=float(100*s/total_s)))
    usd=sum(x['usd_per_unit'] for x in money)/4
    costs=[dict(backbone=x['backbone'],usd_per_unit=float(x['usd_per_unit']),
        ratio_to_minimum_reported_cost=float(x['usd_per_unit']/min(y['usd_per_unit'] for y in money))) for x in money]
    reconciliation=[dict(metric=k,reported=float(reported[k]),recomputed=float(v),reported_minus_recomputed=float(reported[k]-v),unit=u) for k,v,u in [('tokens',total_t,'tokens / accounting unit'),('seconds',total_s,'amortized sum of stage seconds / accounting unit'),('usd',usd,'settled USD / accounting unit')]]
    # Analytical scenarios only. They do not represent new experiments, measured
    # schedules, or performance at the altered maintenance frequencies.
    bystage={x['stage']:x for x in stages}
    scenarios=[]
    for ev in [F('0.05'),F('0.1'),F('0.2')]:
        for ve in [F('0.06'),F('0.12'),F('0.24')]:
            freq={'diagnosis':F(1),'setup':bystage['setup']['executions_per_unit'],'evolution':ev,'verification':ve}
            t=sum(x['tokens']*freq[x['stage']] for x in stages);s=sum(x['seconds']*freq[x['stage']] for x in stages)
            scenarios.append(dict(evolution_executions_per_unit=float(ev),verification_executions_per_unit=float(ve),
                tokens_per_unit=float(t),amortized_stage_seconds_per_unit=float(s),observed_frequency_setting=ev==F('.1') and ve==F('.12'),
                status=('observed-frequency accounting reconstruction from reported actual aggregates' if ev==F('.1') and ve==F('.12') else 'analytical accounting scenario; performance and actual feasibility unmeasured')))
    horizons=[]
    recurring=total_t-bystage['setup']['tokens']*bystage['setup']['executions_per_unit']
    for n in [10,50,100,121,500,1000]:
        horizons.append(dict(assumed_units_per_single_setup=n,tokens_per_unit=float(recurring+bystage['setup']['tokens']/n),
            status='single-initial-setup scenario; maintenance density and stage means held fixed, not measured deployment'))
    savings=[]
    for x in stages[1:]:
        saving=x['tokens']*x['executions_per_unit']/10
        savings.append(dict(stage=x['stage'],assumed_stage_token_reduction_pct=10,total_tokens_saved_per_unit=float(saving),total_token_reduction_pct=float(100*saving/total_t),
            status='arithmetic sensitivity only; no claim about preserved accuracy'))
    return dict(stage_breakdown=stage_rows,monetary_by_backbone=costs,reconciliation=reconciliation,
        totals=dict(tokens_per_unit=float(total_t),amortized_stage_seconds_per_unit=float(total_s),mean_settled_usd_per_unit=float(usd),
            diagnosis_tokens=float(d['tokens']),diagnosis_seconds=float(d['seconds']),maintenance_tokens=float(maintenance_t),maintenance_stage_seconds=float(maintenance_s),
            maintenance_token_share_pct=float(100*maintenance_t/total_t),maintenance_stage_time_share_pct=float(100*maintenance_s/total_s),
            full_to_diagnosis_token_ratio=float(total_t/d['tokens']),maintenance_to_diagnosis_token_ratio=float(maintenance_t/d['tokens']),
            stage_time_sum_to_diagnosis_time_ratio=float(total_s/d['seconds']),maintenance_stage_time_over_diagnosis_pct=float(100*maintenance_s/d['seconds']),
            verification_share_of_maintenance_tokens_pct=float(100*stage_rows[3]['amortized_tokens']/float(maintenance_t)),
            no_setup_recurring_token_floor=float(recurring)),
        frequency_scenarios=scenarios,single_setup_horizon_scenarios=horizons,ten_percent_stage_savings=savings,
        statistics=dict(ci_estimable=False,sd_estimable=False,latency_quantiles_estimable=False,reason='descriptive accounting from reported stage means and four fixed backbone means'))

def run():
    ctx=json.loads(CONTEXT.read_text(encoding='utf-8'));h=hashlib.sha256(SOURCE.read_bytes()).hexdigest();assert h==ctx['source_sha256']
    assert ctx['equal_evaluation_sample_counts_across_backbones'] and ctx['monetary_basis']=='actual_settled_USD'
    r=compute(*parse_source(SOURCE.read_text(encoding='utf-8')))
    r.update(analysis_date='2026-11-10',source_sha256=h,context=ctx,
        input_precision_note='recomputed digits audit arithmetic of displayed rounded inputs; they are not additional measurement precision')
    OUT.mkdir(exist_ok=True)
    (OUT/'analysis_results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    for key in ['stage_breakdown','monetary_by_backbone','reconciliation','frequency_scenarios','single_setup_horizon_scenarios','ten_percent_stage_savings']:
        write_csv(OUT/(key+'.csv'),r[key])
    print(json.dumps(r['totals'],ensure_ascii=False,indent=2))
    return r

if __name__=='__main__':run()
