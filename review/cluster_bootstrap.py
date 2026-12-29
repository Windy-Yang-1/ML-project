"""Paired, user-cluster bootstrap on the freshly re-scored retained checkpoints."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from bootstrap_preds import per_instance

def interval(delta, users, repetitions=5000, seed=7):
    groups,inverse=np.unique(users,return_inverse=True)
    counts=np.bincount(inverse)
    sums=np.bincount(inverse,weights=delta)
    macro=sums/counts
    rng=np.random.default_rng(seed)
    boot,mboot=[],[]
    for start in range(0,repetitions,200):
        idx=rng.integers(0,len(groups),size=(min(200,repetitions-start),len(groups)))
        boot.extend((sums[idx].sum(axis=1)/counts[idx].sum(axis=1)).tolist())
        mboot.extend(macro[idx].mean(axis=1).tolist())
    return {'delta_instance_weighted':float(delta.mean()),'ci95_user_cluster':np.percentile(boot,[2.5,97.5]).tolist(),
            'delta_user_macro':float(macro.mean()),'ci95_user_macro':np.percentile(mboot,[2.5,97.5]).tolist(),
            'n_users':len(groups),'n_instances':len(users),'repetitions':repetitions}

def main():
    folder=ROOT/'review/reevaluation'
    output={}
    for dataset in ('Grocery_and_Gourmet_Food','ML_1MTOPK'):
        prefix='preds_'+dataset+'_'
        models={f.stem[len(prefix):]:per_instance(np.load(f)) for f in sorted(folder.glob(prefix+'*.npy'))}
        users=np.load(folder/f'users_{dataset}.npy')
        output[dataset]={}
        refs=['hop1','bprmf_amazon','lightgcn_amazon'] if dataset.startswith('Grocery') else ['hop1_ml1m','bprmf_ml1m','lightgcn_ml1m']
        for tag,data in models.items():
            row={'HR5_expected':float(data['HR@5_exp'].mean()),'NDCG5_expected':float(data['NDCG@5_exp'].mean()),'vs':{}}
            for ref in refs:
                if ref not in models or tag==ref:
                    continue
                row['vs'][ref]={metric:interval(data[metric]-models[ref][metric],users) for metric in ('HR@5_exp','NDCG@5_exp')}
            output[dataset][tag]=row
            print(dataset,tag, row['HR5_expected'],flush=True)
    (ROOT/'review/cluster_bootstrap.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
