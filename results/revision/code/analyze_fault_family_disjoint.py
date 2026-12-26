#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Recompute author-confirmed final A@1 counts, preserving the replication unit.

Three ONLINE inference repeats on fixed setup/evolve artifacts; no fabricated
query outcomes, incident identities, system-level counts, or pipeline repeats.
"""
from __future__ import annotations
import hashlib, itertools, json, math, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
from analyze_main_multirun import holm, write_csv
from analyze_new_baselines import parse as parse_main, OLD, NEW

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'input/fault-family-disjoint multi run.md'
OUT = ROOT/'tables/family-disjoint'
MODELS = ['GPT-5.5','Claude Sonnet 4.6','GLM-5.2','DeepSeek-V4']
METHODS = ['no-evolve','Raw-history','ExpeL-RCA','Full']
DATASETS = ['OpenRCA','RCAEval']
FOLDS = ['A','B','C']
DENOMS = {'OpenRCA':[121,120,94], 'RCAEval':[90,90,90]}
FAMILIES = {'A':['DELAY','LOSS'], 'B':['CPU','MEM'], 'C':['DISK','SOCKET']}
MODEL_MAP = dict(zip(['GPT 5.5','Claude','GLM','DeepSeek'], MODELS))
EPS = 1e-10

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def parse(source):
    records=[]; model=None; columns=None
    for line_no,line in enumerate(source.read_text(encoding='utf-8').splitlines(),1):
        if line.startswith('### '): model=MODEL_MAP[line[4:].strip()]
        if not line.startswith('|'): continue
        cells=[c.strip() for c in line.strip().strip('|').split('|')]
        if not cells[0]:
            columns=cells[1:]
            assert columns==[f'{d}-{f}' for d in DATASETS for f in FOLDS]
            continue
        if re.fullmatch(r'[- :]+',cells[0]): continue
        method='Full' if cells[0]=='OpsHarness-Full' else cells[0]
        assert model in MODELS and method in METHODS and len(cells)==7
        for label,cell in zip(columns,cells[1:]):
            dataset,fold=label.rsplit('-',1)
            match=re.fullmatch(r'\[([^]]+)\]/(\d+)',cell); assert match,(line_no,cell)
            raw=[int(v.strip()) for v in match[1].split(',')]; den=int(match[2])
            assert len(raw)==3 and den==DENOMS[dataset][FOLDS.index(fold)]
            valid=all(0<=x<=den for x in raw)
            records.append(dict(model=model,method=method,dataset=dataset,fold=fold,
                held_out_families=FAMILIES[fold],denominator=den,counts=raw,
                values=[100*x/den for x in raw],valid=valid,source_line=line_no))
    keys=[(r['model'],r['method'],r['dataset'],r['fold']) for r in records]
    assert len(records)==96 and len(set(keys))==96
    return records

def summarize(x, alpha=.05):
    x=np.asarray(x,dtype=float); n=len(x); mean=float(x.mean()); sd=float(x.std(ddof=1))
    if np.ptp(x)<=EPS: sd=0.
    se=sd/math.sqrt(n); t=float(stats.t.ppf(1-alpha/2,n-1)); h=t*se
    boot=x[np.array(list(itertools.product(range(n),repeat=n)))].mean(axis=1)
    loo=[float(np.delete(x,i).mean()) for i in range(n)]
    return dict(n=n,values=x.tolist(),mean=mean,sd=sd,se=se,
        zero_observed_variance=sd==0.,ci_low=mean-h if sd else None,ci_high=mean+h if sd else None,
        min=float(x.min()),max=float(x.max()),range=float(np.ptp(x)),
        prediction_low=mean-t*sd*math.sqrt(1+1/n) if sd else None,
        prediction_high=mean+t*sd*math.sqrt(1+1/n) if sd else None,
        bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975)),
        loo_mean_min=min(loo),loo_mean_max=max(loo))

def compare(x,y,family_size=None):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);d=x-y;s=summarize(d)
    pp=float(2*stats.t.sf(abs(s['mean']/s['se']),len(d)-1)) if s['sd'] else None
    varx=x.var(ddof=1)/len(x);vary=y.var(ddof=1)/len(y);ws=math.sqrt(varx+vary)
    df=(varx+vary)**2/(varx**2/(len(x)-1)+vary**2/(len(y)-1)) if ws>EPS else None
    wh=float(stats.t.ppf(.975,df)*ws) if df else None
    signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
    exact=float(np.mean(abs((signs*d).mean(axis=1))>=abs(d.mean())-EPS))
    pool=np.r_[x,y];idx=np.array(list(itertools.combinations(range(len(pool)),len(x))))
    perm=pool[idx].mean(axis=1)-(pool.sum()-pool[idx].sum(axis=1))/len(y)
    indep_exact=float(np.mean(abs(perm)>=abs(d.mean())-EPS))
    lows=[]
    for q in itertools.permutations(y):
        z=summarize(x-np.array(q));
        if z['ci_low'] is not None:lows.append(z['ci_low'])
    bh=float(stats.t.ppf(1-.05/(2*family_size),len(d)-1)*s['se']) if family_size and s['sd'] else None
    return dict(delta_mean=s['mean'],delta_sd=s['sd'],delta_values=s['values'],
        zero_observed_delta_variance=s['sd']==0.,paired_ci_low=s['ci_low'],paired_ci_high=s['ci_high'],
        paired_t_p=pp,paired_exact_p=exact,independent_exact_p=indep_exact,
        welch_ci_low=float(d.mean()-wh) if wh is not None else None,
        welch_ci_high=float(d.mean()+wh) if wh is not None else None,
        welch_df=float(df) if df else None,welch_p=float(2*stats.t.sf(abs(d.mean()/ws),df)) if df else None,
        paired_bonferroni_ci_low=float(d.mean()-bh) if bh is not None else None,
        paired_bonferroni_ci_high=float(d.mean()+bh) if bh is not None else None,
        bonferroni_family_size=family_size,
        wins=int(sum(d>EPS)),ties=int(sum(abs(d)<=EPS)),losses=int(sum(d<-EPS)),
        loo_delta_min=s['loo_mean_min'],loo_delta_max=s['loo_mean_max'],
        bootstrap_low=s['bootstrap_low'],bootstrap_high=s['bootstrap_high'],
        pairing_ci_low_min=min(lows) if lows else None,pairing_ci_low_max=max(lows) if lows else None,
        pairing_ci_estimable_permutations=len(lows),pairing_ci_total_permutations=math.factorial(len(y)),
        all_cross_run_wins=int(np.sum(x[:,None]-y[None,:]>EPS)),
        relative_gain_pct=float(d.mean()/y.mean()*100) if y.mean() else None)

def adjust(rows,label):
    for key in ['paired_t_p','welch_p','paired_exact_p','independent_exact_p']:
        for row,p in zip(rows,holm([r[key] if r[key] is not None else 1. for r in rows])):
            row[f'{key}_holm_{label}']=float(p)

def run():
    context_path=SOURCE.parent/'fault_family_disjoint_analysis_context.json'
    context=json.loads(context_path.read_text(encoding='utf-8'));assert context['source_sha256']==digest(SOURCE),'Source changed: rereview context and narrative.'
    records=parse(SOURCE); invalid=[r for r in records if not r['valid']]
    assert not invalid, 'Invalid counts: repair author input before producing complete statistics.'
    cells=[r|summarize(r['values']) for r in records]
    lookup={(r['model'],r['method'],r['dataset'],r['fold']):r for r in cells}
    datasets=[];aggregate_lookup={}
    for model,method,dataset in itertools.product(MODELS,METHODS,DATASETS):
        ar=np.array([lookup[model,method,dataset,f]['values'] for f in FOLDS])
        for weighting in ['Query-pooled','Fold-equal']:
            weights=np.array(DENOMS[dataset],dtype=float) if weighting=='Query-pooled' else np.ones(3)
            weights/=weights.sum();v=np.average(ar,axis=0,weights=weights)
            marginal=[summarize(a,alpha=.05/3) for a in ar]
            joint_ok=all(q['ci_low'] is not None for q in marginal)
            stats_perm=[summarize(np.average(np.array([ar[0],ar[1,list(p)],ar[2,list(q)]]),axis=0,weights=weights)) for p in itertools.permutations(range(3)) for q in itertools.permutations(range(3))]
            row=dict(model=model,method=method,dataset=dataset,weighting=weighting,
                total_query_records=sum(DENOMS[dataset]),weights=weights.tolist(),**summarize(v),
                fold_mean_sd=float(np.std(ar.mean(axis=1),ddof=1)),
                alignment_sensitivity_sd_min=min(z['sd'] for z in stats_perm),
                alignment_sensitivity_sd_max=max(z['sd'] for z in stats_perm),
                alignment_free_bonferroni_low=float(np.dot(weights,[q['ci_low'] for q in marginal])) if joint_ok else None,
                alignment_free_bonferroni_high=float(np.dot(weights,[q['ci_high'] for q in marginal])) if joint_ok else None)
            datasets.append(row);aggregate_lookup[model,method,dataset,weighting]=row
    comparisons=[];fold_comparisons=[];contrasts=[];loo_folds=[]
    for weighting,model,dataset,baseline in itertools.product(['Query-pooled','Fold-equal'],MODELS,DATASETS,METHODS[:-1]):
        x=aggregate_lookup[model,'Full',dataset,weighting]['values'];y=aggregate_lookup[model,baseline,dataset,weighting]['values']
        comparisons.append(dict(model=model,dataset=dataset,baseline=baseline,weighting=weighting,**compare(x,y,24)))
        for omitted in FOLDS:
            idx=[f for f in FOLDS if f!=omitted];w=[DENOMS[dataset][FOLDS.index(f)] if weighting=='Query-pooled' else 1 for f in idx]
            delta=np.average([np.array(lookup[model,'Full',dataset,f]['values'])-lookup[model,baseline,dataset,f]['values'] for f in idx],axis=0,weights=w)
            loo_folds.append(dict(model=model,dataset=dataset,baseline=baseline,weighting=weighting,omitted=omitted,delta_mean=float(delta.mean()),delta_run_min=float(delta.min())))
    for weighting in ['Query-pooled','Fold-equal']:
        wr=[r for r in comparisons if r['weighting']==weighting];adjust(wr,'all_24')
        for dataset in DATASETS:adjust([r for r in wr if r['dataset']==dataset],'within_dataset_12')
        for baseline in METHODS[:-1]:adjust([r for r in wr if r['baseline']==baseline],'within_baseline_8')
    adjust(comparisons,'both_weightings_48')
    # RCAEval's equal fold sizes make its two weightings the identical endpoint.
    unique=[r for r in comparisons if r['dataset']=='OpenRCA' or r['weighting']=='Query-pooled']
    assert len(unique)==36
    adjust(unique,'nonduplicate_weightings_36')
    for row in comparisons:
        if row['dataset']=='RCAEval' and row['weighting']=='Fold-equal':
            same=next(r for r in unique if (r['model'],r['dataset'],r['baseline'])==(row['model'],row['dataset'],row['baseline']))
            row.update({k:v for k,v in same.items() if k.endswith('_holm_nonduplicate_weightings_36')})
    for model,dataset,fold,baseline in itertools.product(MODELS,DATASETS,FOLDS,METHODS[:-1]):
        fold_comparisons.append(dict(model=model,dataset=dataset,fold=fold,baseline=baseline,
            **compare(lookup[model,'Full',dataset,fold]['values'],lookup[model,baseline,dataset,fold]['values'])))
    adjust(fold_comparisons,'fold_72')
    for model,dataset,(a,b) in itertools.product(MODELS,DATASETS,[('Raw-history','no-evolve'),('ExpeL-RCA','no-evolve'),('ExpeL-RCA','Raw-history')]):
        contrasts.append(dict(model=model,dataset=dataset,method_a=a,method_b=b,
            **compare(aggregate_lookup[model,a,dataset,'Query-pooled']['values'],aggregate_lookup[model,b,dataset,'Query-pooled']['values'])))
    adjust(contrasts,'exploratory_24')
    across=[]
    for method,dataset,weighting in itertools.product(METHODS,DATASETS,['Query-pooled','Fold-equal']):
        across.append(dict(method=method,dataset=dataset,weighting=weighting,
            mean=float(np.mean([aggregate_lookup[m,method,dataset,weighting]['mean'] for m in MODELS])),
            note='descriptive equal-backbone mean; backbones are not independent repetitions'))
    main_source=SOURCE.parent/'main exp multi run.md';new_source=SOURCE.parent/'new baselines multi run.md'
    old,_=parse_main(main_source,OLD);new,_=parse_main(new_source,NEW);main={**old,**new}
    main_comparisons=[];main_lookup={};gain_changes=[]
    for model,method,dataset in itertools.product(MODELS,METHODS,DATASETS):
        systems=['Tel','Bank','Mkt'] if dataset=='OpenRCA' else ['OB','SS','TT']
        rr=[main[model,method,s,'A@1'] for s in systems];ar=np.array([r['values'] for r in rr]);weights=[r['denominator'] for r in rr]
        vmicro=np.average(ar,axis=0,weights=weights);vmacro=ar.mean(axis=0)
        fd=aggregate_lookup[model,method,dataset,'Query-pooled'];main_lookup[model,method,dataset]=float(vmicro.mean())
        main_comparisons.append(dict(model=model,method=method,dataset=dataset,
            main_query_pooled_mean=float(vmicro.mean()),main_query_pooled_sd=float(vmicro.std(ddof=1)),
            main_system_macro_mean=float(vmacro.mean()),main_query_records=sum(weights),
            family_query_pooled_mean=fd['mean'],family_query_pooled_sd=fd['sd'],family_query_records=fd['total_query_records'],
            family_minus_main_pp=float(fd['mean']-vmicro.mean()),
            interpretation='descriptive cross-protocol difference, different test cohorts and repeat scopes; not a causal generalization penalty'))
    for model,dataset,baseline in itertools.product(MODELS,DATASETS,METHODS[:-1]):
        r=next(r for r in comparisons if r['model']==model and r['dataset']==dataset and r['baseline']==baseline and r['weighting']=='Query-pooled')
        maingain=main_lookup[model,'Full',dataset]-main_lookup[model,baseline,dataset]
        gain_changes.append(dict(model=model,dataset=dataset,baseline=baseline,
            main_gain_pp=maingain,family_gain_pp=r['delta_mean'],descriptive_gain_change_pp=r['delta_mean']-maingain))
    duplicates=defaultdict(list)
    for r in cells:duplicates[(r['denominator'],tuple(r['counts']))].append({k:r[k] for k in ['model','method','dataset','fold']})
    duplicate_arrays=[dict(denominator=k[0],counts=list(k[1]),cells=v) for k,v in duplicates.items() if len(v)>1]
    sources=[SOURCE,main_source,new_source,ROOT/context['split_definition_source'],ROOT/'context/family-evidence-scope.json']
    result=dict(analysis_date='2026-11-09',source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sources},context=context,
        models=MODELS,methods=METHODS,datasets_order=DATASETS,denominators=DENOMS,held_out_families=FAMILIES,
        counts=dict(arrays=len(cells),scalars=sum(len(r['counts']) for r in cells),invalid_arrays=len(invalid),zero_sd_cells=sum(r['zero_observed_variance'] for r in cells),duplicate_array_groups=len(duplicate_arrays)),
        cells=cells,dataset_statistics=datasets,dataset_comparisons=comparisons,fold_comparisons=fold_comparisons,
        baseline_contrasts=contrasts,leave_one_fold_out=loo_folds,across_backbone_means=across,
        main_comparisons=main_comparisons,main_gain_comparisons=gain_changes,duplicate_arrays=duplicate_arrays)
    OUT.mkdir(exist_ok=True)
    (OUT/'analysis_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    for key in ['cells','dataset_statistics','dataset_comparisons','fold_comparisons','baseline_contrasts','leave_one_fold_out','across_backbone_means','main_comparisons','main_gain_comparisons','duplicate_arrays']:
        write_csv(OUT/(key+'.csv'),result[key])
    raw=[{k:r[k] for k in ['model','method','dataset','fold','denominator','source_line']}|dict(run_id=i,count=c,score=100*c/r['denominator']) for r in records for i,c in enumerate(r['counts'],1)]
    write_csv(OUT/'raw_run_values.csv',raw)
    print(json.dumps(result['counts'],ensure_ascii=False))
    return result

if __name__=='__main__': run()
