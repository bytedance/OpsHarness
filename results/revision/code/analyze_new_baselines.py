#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Recompute genuine author-supplied aggregate counts; never infer per-query outcomes.
Writes a separate analysis bundle, leaving both input exports and older analyses intact.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, re, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from analyze_main_multirun import summary, holm, exact_sign_flip, write_csv

ROOT=Path(__file__).resolve().parents[1]
MODELS=['GPT-5.5','Claude Sonnet 4.6','GLM-5.2','DeepSeek-V4']
OLD=['RCA-Agent','mABC','Direct','ICL','no-evolve','Full']
NEW=['Raw-history','Persistent-memory','ExpeL-RCA']
METHODS=OLD[:-1]+NEW+['Full']
SYSTEMS=['Tel','Bank','Mkt','OB','SS','TT']
METRICS=['A@1','A@3','Avg']
DENOMS=[11,28,30,18,18,18]
DATASETS={'OpenRCA':[0,1,2],'RCAEval':[3,4,5]}
BOOTIDX=np.array(list(itertools.product(range(5),repeat=5)))
PERMIDX=np.array(list(itertools.permutations(range(5))))
COMBIDX=np.array(list(itertools.combinations(range(10),5)))

def parse(path, methods):
    data={}; extra=[]; model=None
    for line_no,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if line.startswith('### '): model=line[4:].strip()
        if not line.startswith('|'): continue
        cells=[c.strip() for c in line.strip().strip('|').split('|')]
        if cells[0]=='Framework' or re.fullmatch(r'[- :]+',cells[0]): continue
        name=cells[0]
        method='Direct' if '(Direct)' in name else 'ICL' if '(ICL)' in name else 'no-evolve' if '(no-evolve)' in name else 'Full' if name=='OpsHarness' else name
        assert model in MODELS and method in methods,(line_no,name)
        assert len(cells) in (19,20),(line_no,len(cells))
        for j,cell in enumerate(cells[1:19]):
            m=re.fullmatch(r'\[([^]]+)\](?:/(\d+))?',cell); assert m,(line_no,cell)
            raw=[float(x) for x in m[1].split(',')]; assert len(raw)==5 and all(math.isfinite(x) for x in raw)
            system=SYSTEMS[j//3]; metric=METRICS[j%3]; den=int(m[2]) if m[2] else None
            assert (den==DENOMS[j//3] and all(x==int(x) for x in raw)) if metric!='Avg' else den is None
            key=(model,method,system,metric); assert key not in data
            data[key]=dict(model=model,method=method,system=system,metric=metric,raw=raw,values=[x/den*100 for x in raw] if den else raw,denominator=den,source_file=path.name,source_line=line_no,original_method=name)
        if len(cells)==20 and cells[19]:
            v=json.loads(cells[19]); assert len(v)==5 and all(math.isfinite(x) for x in v)
            extra.append(dict(model=model,method=method,values=v,source_file=path.name,source_line=line_no,reason='excluded_unlabeled_trailing_column_not_analyzed'))
    assert len(data)==len(MODELS)*len(methods)*len(SYSTEMS)*len(METRICS),len(data)
    return data,extra

def rich_summary(x):
    x=np.asarray(x); s=summary(x)
    s.update(values=x.tolist(), future_run_pi_low=s['mean']-stats.t.ppf(.975,4)*s['sd']*math.sqrt(1.2),future_run_pi_high=s['mean']+stats.t.ppf(.975,4)*s['sd']*math.sqrt(1.2))
    b=x[BOOTIDX].mean(axis=1)
    s.update(run_only_percentile_bootstrap_low=float(np.quantile(b,.025)),run_only_percentile_bootstrap_high=float(np.quantile(b,.975)))
    return s

def compare(x,y, detailed=False, simultaneous_m=None):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float); d=x-y; s=summary(d)
    degenerate=bool(np.ptp(d)<=1e-10)
    if degenerate: s['sd']=0.; s['se']=0.
    vx=x.var(ddof=1)/5; vy=y.var(ddof=1)/5; se=math.sqrt(vx+vy)
    if se:
        df=(vx+vy)**2/(vx**2/4+vy**2/4); half=stats.t.ppf(.975,df)*se
        wp=float(stats.t.sf(abs(d.mean()/se),df)*2)
    else: df=half=wp=None
    pp=float(stats.t.sf(abs(s['mean']/s['se']),4)*2) if s['se'] else None
    row=dict(delta_mean=s['mean'],delta_sd=s['sd'],zero_observed_delta_variance=degenerate,paired_ci_low=s['ci_low'] if s['sd'] else None,paired_ci_high=s['ci_high'] if s['sd'] else None,
             paired_t_p=pp,paired_exact_p=exact_sign_flip(d),welch_ci_low=float(d.mean()-half) if half is not None else None,welch_ci_high=float(d.mean()+half) if half is not None else None,
             welch_df=float(df) if df is not None else None,welch_p=wp,
             same_index_wins=int(sum(d>1e-10)),same_index_ties=int(sum(abs(d)<=1e-10)),same_index_losses=int(sum(d< -1e-10)),delta_values=d.tolist(),
             loo_run_delta_min=s['loo_mean_min'],loo_run_delta_max=s['loo_mean_max'],relative_gain_pct=float(d.mean()/y.mean()*100) if y.mean() else None)
    if simultaneous_m:
        h=stats.t.ppf(1-.05/(2*simultaneous_m),df)*se if se else None
        ph=stats.t.ppf(1-.05/(2*simultaneous_m),4)*s['se']
        row.update(bonferroni_family_size=simultaneous_m,welch_bonf_ci_low=float(d.mean()-h) if h is not None else None,welch_bonf_ci_high=float(d.mean()+h) if h is not None else None,
                   paired_bonf_ci_low=s['mean']-ph if s['sd'] else None,paired_bonf_ci_high=s['mean']+ph if s['sd'] else None)
    if detailed:
        pds=x[None,:]-y[PERMIDX]; psds=pds.std(axis=1,ddof=1); halves=stats.t.ppf(.975,4)*psds/math.sqrt(5)
        combined=np.r_[x,y]; permstats=(combined[COMBIDX].sum(axis=1)*2-combined.sum())/5
        row.update(pairing_ci_low_min=float(d.mean()-halves.max()),pairing_ci_low_max=float(d.mean()-halves.min()),pairing_ci_high_min=float(d.mean()+halves.min()),pairing_ci_high_max=float(d.mean()+halves.max()),
                   independent_exact_permutation_p=float(np.mean(abs(permstats)>=abs(d.mean())-1e-10)),
                   all_pair_run_win_fraction=float(np.mean(x[:,None]-y[None,:]>1e-10)),
                   all_pair_run_tie_fraction=float(np.mean(abs(x[:,None]-y[None,:])<=1e-10)),
                   leave_any_one_from_each_group_delta_min=float(min((x.sum()-a)/4-(y.sum()-b)/4 for a in x for b in y)),
                   leave_any_one_from_each_group_delta_max=float(max((x.sum()-a)/4-(y.sum()-b)/4 for a in x for b in y)))
        b=d[BOOTIDX].mean(axis=1)
        row.update(paired_run_bootstrap_low=float(np.quantile(b,.025)),paired_run_bootstrap_high=float(np.quantile(b,.975)))
    return row

def adjust(rows,label,extra=False):
    tests=['welch_p','paired_t_p','paired_exact_p']+(['independent_exact_permutation_p'] if extra else [])
    for test in tests:
        ps=[r.get(test) if r.get(test) is not None else 1. for r in rows]
        for r,p in zip(rows,holm(ps)): r[f'{test}_holm_{label}']=p

def analyze(old_source,new_source,out,context_path):
    old,old_extra=parse(old_source,OLD); new,new_extra=parse(new_source,NEW); records={**old,**new}
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [old_source,new_source]}
    context=json.loads(context_path.read_text(encoding='utf-8')) if context_path.exists() else {}
    if context.get('source_sha256')!=hashes: context={}
    issues=[]; cells=[]; raw=[]
    for key,item in records.items():
        cells.append({k:v for k,v in item.items() if k!='raw'}|summary(item['values']))
        for i,(v,r) in enumerate(zip(item['values'],item['raw']),1):
            raw.append({k:z for k,z in item.items() if k not in ('raw','values')}|dict(run_index=i,raw_value=r,value=v))
            if v<0 or v>100: issues.append(dict(kind='out_of_bounds',key=list(key),run=i,value=v))
    for model,method,system in itertools.product(MODELS,METHODS,SYSTEMS):
        ar=[records[model,method,system,k]['values'] for k in METRICS]
        for i,(a1,a3,avg) in enumerate(zip(*ar),1):
            if a1>a3+1e-10: issues.append(dict(kind='A1_exceeds_A3',model=model,method=method,system=system,run=i,a1=a1,a3=a3))
            if avg+.050000001<a3: issues.append(dict(kind='Avg_below_A3_conditional_on_full_score',model=model,method=method,system=system,run=i,a3=a3,avg=avg))
    aggregates=[]; datasets=[]; lookup={}
    for model,method,metric in itertools.product(MODELS,METHODS,METRICS):
        ar=np.array([records[model,method,s,metric]['values'] for s in SYSTEMS])
        for scope,idx in [('All',list(range(6))),*DATASETS.items()]:
            for weighting in ('Macro','Micro'):
                weights=np.ones(len(idx))/len(idx) if weighting=='Macro' else np.array(DENOMS)[idx]/sum(np.array(DENOMS)[idx])
                v=np.average(ar[idx],axis=0,weights=weights)
                marginal=[summary(a,alpha=.05/len(idx)) for a in ar[idx]]
                row=dict(model=model,method=method,metric=metric,scope=scope,weighting=weighting,**rich_summary(v),
                         alignment_free_bonf_low=float(np.dot(weights,[s['ci_low'] for s in marginal])),alignment_free_bonf_high=float(np.dot(weights,[s['ci_high'] for s in marginal])))
                lookup[model,method,metric,scope,weighting]=row
                (aggregates if scope=='All' else datasets).append(row)
    full=[]
    for weighting,metric,model,baseline in itertools.product(['Macro','Micro'],METRICS,MODELS,METHODS[:-1]):
        x=lookup[model,'Full',metric,'All',weighting]['values']; y=lookup[model,baseline,metric,'All',weighting]['values']
        full.append(dict(weighting=weighting,metric=metric,model=model,baseline=baseline,new_baseline=baseline in NEW,**compare(x,y,detailed=True,simultaneous_m=12 if metric=='A@1' and baseline in NEW else None)))
    for weighting in ('Macro','Micro'):
        wr=[r for r in full if r['weighting']==weighting]
        for n,label in [(True,'new'),(False,'all')]:
            rr=[r for r in wr if r['new_baseline'] or not n]
            for endpoints,suffix in [(['A@1'],'primary'),(['A@3','Avg'],'secondary'),(METRICS,'all_metrics')]:
                group=[r for r in rr if r['metric'] in endpoints]
                adjust(group,f'{label}_{suffix}_{len(group)}',extra=True)
    contrasts=[]
    pairs=[(n,o) for n in NEW for o in OLD[:-1]]+list(itertools.combinations(NEW,2))
    for a,b in pairs:
        for metric,model in itertools.product(METRICS,MODELS):
            x=lookup[model,a,metric,'All','Macro']['values']; y=lookup[model,b,metric,'All','Macro']['values']
            contrasts.append(dict(method_a=a,method_b=b,model=model,metric=metric,**compare(x,y)))
    adjust(contrasts,f'exploratory_{len(contrasts)}')
    dcomparisons=[]; scomparisons=[]
    for scope,metric,model,baseline in itertools.product(DATASETS,METRICS,MODELS,NEW):
        x=lookup[model,'Full',metric,scope,'Macro']['values']; y=lookup[model,baseline,metric,scope,'Macro']['values']
        dcomparisons.append(dict(scope=scope,metric=metric,model=model,baseline=baseline,**compare(x,y)))
    for endpoints,label in [(['A@1'],'primary_24'),(['A@3','Avg'],'secondary_48'),(METRICS,'all_72')]: adjust([r for r in dcomparisons if r['metric'] in endpoints],'dataset_'+label)
    for system,metric,model,baseline in itertools.product(SYSTEMS,METRICS,MODELS,NEW):
        x=records[model,'Full',system,metric]['values']; y=records[model,baseline,system,metric]['values']
        scomparisons.append(dict(system=system,metric=metric,model=model,baseline=baseline,**compare(x,y)))
    for endpoints,label in [(['A@1'],'primary_72'),(['A@3','Avg'],'secondary_144'),(METRICS,'all_216')]: adjust([r for r in scomparisons if r['metric'] in endpoints],'system_'+label)
    loo=[]
    for model,baseline,metric in itertools.product(MODELS,NEW,METRICS):
        for omitted in SYSTEMS:
            ds=np.array([np.array(records[model,'Full',s,metric]['values'])-records[model,baseline,s,metric]['values'] for s in SYSTEMS if s!=omitted]).mean(axis=0)
            loo.append(dict(model=model,baseline=baseline,metric=metric,omitted=omitted,delta_mean=float(ds.mean())))
    across=[dict(method=m,metric=k,macro_mean=float(np.mean([lookup[b,m,k,'All','Macro']['mean'] for b in MODELS])),micro_mean=float(np.mean([lookup[b,m,k,'All','Micro']['mean'] for b in MODELS]))) for m,k in itertools.product(METHODS,METRICS)]
    dup=defaultdict(list)
    for key,r in new.items(): dup[(key[3],tuple(r['raw']))].append(list(key))
    duplicate_arrays=[dict(metric=k[0],raw=list(k[1]),cells=v) for k,v in dup.items() if len(v)>1]
    result=dict(analysis_date='2026-11-09',source_sha256=hashes,context=context,
                primary_inference='paired_t_by_confirmed_run_id' if context.get('cross_file_run_index_alignment_confirmed') else 'design_not_confirmed_both_conditional',
                matched_controls_evidence='author_confirmed_experiment_protocol' if context.get('matched_test_set_scorer_history_backbone_budget_confirmed') else 'not_confirmed',models=MODELS,methods=METHODS,new_methods=NEW,systems=SYSTEMS,denominators=DENOMS,
                counts=dict(new_method_system_cells=72,new_metric_arrays=len(new),new_values=len(new)*5,old_metric_arrays=len(old),all_metric_arrays=len(records),all_values=len(records)*5,excluded_new_trailing_values=len(new_extra)*5,new_zero_sd_cells=sum(r['sd']==0 and r['method'] in NEW for r in cells),issues=len(issues)),
                cells=cells,aggregates=aggregates,datasets=datasets,full_comparisons=full,exploratory_comparisons=contrasts,dataset_comparisons=dcomparisons,system_comparisons=scomparisons,leave_one_system_out=loo,across_models=across,issues=issues,duplicate_new_metric_arrays=duplicate_arrays,excluded_columns=old_extra+new_extra)
    out.mkdir(parents=True,exist_ok=True)
    (out/'analysis_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    for name,rows in [('raw_run_values',raw),('cell_statistics',cells),('aggregate_statistics',aggregates),('dataset_statistics',datasets),('full_comparisons',full),('new_vs_old_exploratory',contrasts),('dataset_comparisons',dcomparisons),('system_comparisons',scomparisons),('leave_one_system_out',loo),('across_model_means',across),('audit_issues',issues),('excluded_trailing_columns',old_extra+new_extra)]: write_csv(out/(name+'.csv'),rows)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=ROOT/'tables/main-all-methods'); a=p.parse_args()
    r=analyze(ROOT/'input/main exp multi run.md',ROOT/'input/new baselines multi run.md',a.out,ROOT/'input/new_baselines_analysis_context.json')
    print(json.dumps(r['counts'],ensure_ascii=False))
