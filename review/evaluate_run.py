from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
import numpy as np
import torch
import tie_aware_eval as T
from fast_evaluation import predictions_for

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--tag',default='retrained_seed0')
    args=p.parse_args()
    torch.set_num_threads(4)
    run=Path(args.run).resolve()
    checkpoint=run/'best.pt'
    info=json.loads((run/'best.pt.json').read_text(encoding='utf-8'))
    if info.get('exit_code')!=0:
        raise ValueError('Only completed runs can be evaluated.')
    dataset=info['config']['dataset']
    corpus=T.load_corpus(dataset)
    model,_,cfg=T.build_model(str(checkpoint),corpus)
    start=time.perf_counter()
    predictions,checked=predictions_for(model,corpus,verify_rows=5)
    folder=ROOT/'review/reevaluation'
    np.save(folder/f'preds_{dataset}_{args.tag}.npy',predictions)
    np.save(folder/f'users_{dataset}.npy',corpus.data_df['test']['user_id'].to_numpy())
    metrics=T.tie_metrics(predictions)
    metrics.update(config=cfg,candidate_count=int(predictions.shape[1]),source_checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                   source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),scalar_feature_pairs_checked=checked,
                   seconds=time.perf_counter()-start,independent_retraining=True)
    (folder/f'metrics_{dataset}_{args.tag}.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    short=ROOT/'review/checkpoints'/f'{dataset}_{args.tag}.pt'
    shutil.copyfile(checkpoint,short)
    shutil.copyfile(run/'best.pt.json',str(short)+'.json')
    print('HR5=',metrics['HR@5'],'NDCG5=',metrics['NDCG@5'])

if __name__=='__main__':
    main()
