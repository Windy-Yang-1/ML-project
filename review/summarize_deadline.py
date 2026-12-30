"""Summarize only completed runs and complete evaluation cohorts."""
from pathlib import Path
import json
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'

def bootstrap(delta,repetitions=5000,seed=7):
    rng=np.random.default_rng(seed)
    values=[]
    for start in range(0,repetitions,100):
        idx=rng.integers(0,len(delta),size=(min(100,repetitions-start),len(delta)))
        values.extend(delta[idx].mean(axis=1).tolist())
    return [float(v) for v in np.percentile(values,[2.5,97.5])]

def main():
    jobs=[]
    for path in sorted((ROOT/'runs').glob('deadline_*/best.pt.json')):
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta.get('exit_code')!=0:
            continue
        log=(path.parent/'train.log').read_text(encoding='utf-8',errors='replace')
        test=re.findall(r'Test After Training:\s*\(([^\n]+)\)',log)
        metrics={}
        if test:
            metrics={key:float(value) for key,value in re.findall(r'((?:HR|NDCG)@\d+):([\d.]+)',test[-1])}
        jobs.append({'run_id':path.parent.name,'epochs_completed':meta.get('epochs_completed'),
                     'stopped_for_time_budget':meta.get('stopped_for_time_budget',False),
                     'selection':meta.get('selection_metric'),'config':meta['config'],'sampled_test_log_metrics':metrics,
                     'checkpoint_sha256':meta.get('checkpoint_sha256')})
    evaluations={}
    groups={}
    for path in sorted(OUT.glob('full_*.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        key=path.stem
        evaluations[key]={k:v for k,v in data.items() if k!='per_user'}
        users=tuple(row['user_id'] for row in data['per_user'])
        group=(data['protocol']['dataset'],users)
        groups.setdefault(group,{})[data['tag']]=data
    comparisons=[]
    for (dataset,users),models in groups.items():
        targets=[name for name in models if 'extended' in name]
        refs=[name for name in models if any(token in name for token in ['naive','jaccard','bprmf','lightgcn'])]
        for tag in targets:
            for ref in refs:
                entry={'dataset':dataset,'n_users':len(users),'model':tag,'reference':ref,'metrics':{}}
                for metric in ['Recall@20','NDCG@20']:
                    delta=np.array([r[metric] for r in models[tag]['per_user']])-np.array([r[metric] for r in models[ref]['per_user']])
                    entry['metrics'][metric]={'delta':float(delta.mean()),'ci95_paired_users':bootstrap(delta)}
                comparisons.append(entry)
    original_path=OUT/'original_gowalla_exact_jaccard.json'
    original=None
    if original_path.exists():
        original=json.loads(original_path.read_text(encoding='utf-8'))
        original={k:v for k,v in original.items() if k!='per_user'}
    result={'completed_training_runs':jobs,'full_catalog_evaluations':evaluations,'paired_user_comparisons':comparisons,
            'original_gowalla_exact_baseline':original,'bootstrap_note':'5000 paired user resamples; fixed checkpoints/cohort, no training-seed or model-selection uncertainty.'}
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Completed trainings:',len(jobs),'full catalog evaluations:',len(evaluations),'paired comparisons:',len(comparisons))
    for job in jobs:
        print(job['run_id'],job['epochs_completed'],job['sampled_test_log_metrics'])

if __name__=='__main__':
    main()
