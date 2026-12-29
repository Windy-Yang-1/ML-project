"""Re-score every retained checkpoint, preserving historical analysis JSONs."""
from pathlib import Path
import gc
import hashlib
import json
import os
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'analysis'),str(ROOT/'src')]
import numpy as np
import torch
import tie_aware_eval as T
from fast_evaluation import predictions_for as fast_predictions


def main():
    torch.set_num_threads(4)
    output=ROOT/'review'/'reevaluation'
    output.mkdir(exist_ok=True)
    short=ROOT/'review'/'checkpoints'
    short.mkdir(exist_ok=True)
    jobs={}
    missing=[]
    previous=ROOT/'review/checkpoint_manifest.json'
    retained={}
    if previous.exists():
        retained={r['source_filename']:r for r in json.loads(previous.read_text(encoding='utf-8'))['available']}
    for file in sorted((ROOT/'analysis').glob('tie_aware_*.json')):
        data=json.loads(file.read_text(encoding='utf-8'))
        if 'checkpoint' not in data:
            continue
        name=data['checkpoint']
        model_name=name.split('__')[0]
        checkpoint=ROOT/'model'/model_name/name
        longpath=Path('\\\\?\\'+str(checkpoint)) if os.name=='nt' else checkpoint
        if not longpath.exists() and name in retained:
            longpath=ROOT/retained[name]['file']
        if not longpath.exists():
            missing.append(file.name)
            continue
        dataset=data['config']['dataset']
        tag=file.stem[len('tie_aware_'+dataset+'_'):]
        jobs.setdefault(name,{'checkpoint':str(longpath),'source_filename':name,'dataset':dataset,'tag':tag,'historical':[]})['historical'].append((file.name,data))
    manifest=[]
    corpora={}
    for index,job in enumerate(jobs.values(),start=1):
        dataset,tag=job['dataset'],job['tag']
        print(f'[{index}/{len(jobs)}] {dataset}/{tag}',flush=True)
        start=time.perf_counter()
        corpus=corpora.setdefault(dataset,None)
        if corpus is None:
            corpus=T.load_corpus(dataset)
            corpora[dataset]=corpus
        model,model_class,cfg=T.build_model(job['checkpoint'],corpus)
        if cfg['model_name']=='BidirectionalJaccard':
            predictions,checked=fast_predictions(model,corpus,batch_size=64,verify_rows=5)
        else:
            predictions=T.predictions_for(model,model_class,corpus,batch_size=512)
            checked=0
        np.save(output/f'preds_{dataset}_{tag}.npy',predictions)
        users=corpus.data_df['test']['user_id'].to_numpy()
        np.save(output/f'users_{dataset}.npy',users)
        metrics=T.tie_metrics(predictions)
        metrics.update(config=cfg,candidate_count=int(predictions.shape[1]),
                       source_checkpoint=job['source_filename'],
                       source_sha256=hashlib.sha256(Path(job['checkpoint']).read_bytes()).hexdigest(),
                       scalar_feature_pairs_checked=checked,seconds=time.perf_counter()-start)
        metrics['historical_comparisons']=[]
        for filename,old in job['historical']:
            max_diff=max(abs(metrics[m][c]-old[m][c]) for m in ('HR@5','NDCG@5','HR@50','NDCG@50') for c in ('pessimistic','expected','optimistic'))
            metrics['historical_comparisons'].append({'file':filename,'max_metric_difference':max_diff,'matches_to_4_decimals':max_diff<0.00005})
        (output/f'metrics_{dataset}_{tag}.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
        shortpath=short/f'{dataset}_{tag}.pt'
        if os.path.normcase(os.path.abspath(job['checkpoint'])) != os.path.normcase(os.path.abspath(shortpath)):
            shutil.copyfile(job['checkpoint'],shortpath)
        manifest.append({'file':shortpath.relative_to(ROOT).as_posix(),'config':cfg,'source_filename':job['source_filename'],'sha256':metrics['source_sha256']})
        (Path(str(shortpath)+'.json')).write_text(json.dumps({'config':cfg,'sha256':metrics['source_sha256']},ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT/'review/checkpoint_manifest.json').write_text(json.dumps({'available':manifest,'missing_historical':missing},ensure_ascii=False,indent=2),encoding='utf-8')
        print(f"  HR5={metrics['HR@5']['expected']:.6f}, checked={checked}, seconds={metrics['seconds']:.1f}, matches={metrics['historical_comparisons']}",flush=True)
        del model,predictions
        gc.collect()
    for dataset in corpora:
        from models.general.POP import POP
        from types import SimpleNamespace
        corpus=corpora[dataset]
        args=SimpleNamespace(device=torch.device('cpu'),model_path='',buffer=1,num_neg=1,dropout=0,test_all=0)
        model=POP(args,corpus)
        predictions=T.predictions_for(model,POP,corpus,batch_size=512)
        np.save(output/f'preds_{dataset}_pop.npy',predictions)
        metrics=T.tie_metrics(predictions)
        metrics['candidate_count']=int(predictions.shape[1])
        (output/f'metrics_{dataset}_pop.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        print(dataset,'POP',metrics['HR@5'],flush=True)

if __name__=='__main__':
    main()
