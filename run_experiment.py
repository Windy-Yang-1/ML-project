"""Portable fixed-configuration runs with unique paths and provenance metadata."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['Grocery_and_Gourmet_Food','ML_1MTOPK','Gowalla_BIGCF'],default='Grocery_and_Gourmet_Food')
    p.add_argument('--model',choices=['BidirectionalJaccard','BPRMF','LightGCN','POP'],default='BidirectionalJaccard')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--hop',type=int,default=2)
    p.add_argument('--way',type=int,default=2)
    p.add_argument('--signature',type=int,default=128)
    p.add_argument('--hash_family',choices=['affine','permutation'],default='affine')
    p.add_argument('--compact_signatures',type=int,default=0)
    p.add_argument('--cache_training_negatives',type=int,default=0)
    p.add_argument('--selection_mode',choices=['validation','last'],default='validation')
    p.add_argument('--final_test_evaluation',type=int,default=1)
    p.add_argument('--lr',type=float,default=None)
    p.add_argument('--emb_size',type=int,default=64)
    p.add_argument('--batch_size',type=int,default=256)
    p.add_argument('--main_metric',default='NDCG@5')
    p.add_argument('--early_stop',type=int,default=3)
    p.add_argument('--train_seconds',type=int,default=0)
    p.add_argument('--run_id',default=None)
    p.add_argument('--dry_run',action='store_true')
    args=p.parse_args()
    if args.dataset=='Gowalla_BIGCF' and (args.selection_mode!='last' or args.final_test_evaluation!=0):
        p.error('Gowalla original split requires --selection_mode last --final_test_evaluation 0; evaluate with review/full_catalog_eval.py.')
    runid=args.run_id or datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.model
    if Path(runid).name!=runid:
        raise ValueError('run_id must be a single directory name')
    run=ROOT/'runs'/runid
    lr=args.lr if args.lr is not None else (1e-4 if args.model=='BidirectionalJaccard' else 1e-3)
    config=dict(model_name=args.model,dataset=args.dataset,random_seed=args.seed,lr=lr,l2=1e-6,emb_size=args.emb_size,batch_size=args.batch_size)
    if args.model=='BidirectionalJaccard':
        config.update(signature_size=args.signature,hash_family=args.hash_family,compact_signatures=args.compact_signatures,cache_training_negatives=args.cache_training_negatives,max_hop=args.hop,max_way=args.way,include_item_side=1,include_user_side=1,mlp_hidden=[64,32])
    elif args.model=='LightGCN':
        config['n_layers']=3
        config['l2']=1e-8
    elif args.model=='POP':
        config={k:v for k,v in config.items() if k in ('model_name','dataset','random_seed')}
    command=[sys.executable,str(ROOT/'src/main.py'),'--path',str(ROOT/'data'),
             '--model_name',args.model,'--dataset',args.dataset,'--random_seed',str(args.seed),
             '--epoch',str(args.epochs),'--early_stop',str(args.early_stop),'--main_metric',args.main_metric,
             '--train_seconds',str(args.train_seconds),
             '--selection_mode',args.selection_mode,'--final_test_evaluation',str(args.final_test_evaluation),
             '--num_workers','0','--fast_eval','1','--gpu',' ','--test_before_training','0','--test_epoch','-1',
             '--save_final_results','0','--model_path',str(run/'best.pt'),'--log_file',str(run/'train.log')]
    if args.model!='POP':
        command.extend(['--resume_dir',str(run/'resume')])
    for key,value in config.items():
        if key not in ('model_name','dataset','random_seed'):
            command.extend(['--'+key,*[str(v) for v in value]] if isinstance(value,list) else ['--'+key,str(value)])
    if args.model=='POP':
        command.extend(['--train','0'])
    if args.dry_run:
        print(json.dumps({'config':config,'command':command},ensure_ascii=False,indent=2))
        return
    run.mkdir(parents=True)
    metadata={'config':config,'epochs_requested':args.epochs,'selection_mode':args.selection_mode,'selection_metric':args.main_metric if args.selection_mode=='validation' else 'fixed_final_epoch',
              'checkpoint_granularity':'completed_epoch','resume_state':str(run/'resume/state.pt'),
              'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['src/models/general/BidirectionalJaccard.py','src/helpers/BaseRunner.py','analysis/fast_evaluation.py']},
              'command':command,'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scipy')},
              'data_sha256':{phase:hashlib.sha256((ROOT/'data'/args.dataset/(phase+'.csv')).read_bytes()).hexdigest() for phase in ('train','dev','test')}}
    (run/'best.pt.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    env=os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    env['OMP_NUM_THREADS']='4'
    result=subprocess.run(command,cwd=ROOT/'src',env=env)
    metadata['exit_code']=result.returncode
    import re
    log=(run/'train.log').read_text(encoding='utf-8',errors='replace') if (run/'train.log').exists() else ''
    epochs=re.findall(r'Epoch\s+(\d+)\s+loss=',log)
    metadata['epochs_completed']=max(map(int,epochs),default=0)
    metadata['stopped_for_time_budget']='TRAIN_TIME_BUDGET_REACHED' in log
    if (run/'best.pt').exists():
        metadata['checkpoint_sha256']=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    (run/'best.pt.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Run directory:',run)
    sys.exit(result.returncode)

if __name__=='__main__':
    main()
