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
    p.add_argument('--dataset',choices=['Grocery_and_Gourmet_Food','ML_1MTOPK'],default='Grocery_and_Gourmet_Food')
    p.add_argument('--model',choices=['BidirectionalJaccard','BPRMF','LightGCN','POP'],default='BidirectionalJaccard')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--hop',type=int,default=2)
    p.add_argument('--way',type=int,default=2)
    p.add_argument('--signature',type=int,default=128)
    p.add_argument('--lr',type=float,default=None)
    p.add_argument('--dry_run',action='store_true')
    args=p.parse_args()
    runid=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.model
    run=ROOT/'runs'/runid
    lr=args.lr if args.lr is not None else (1e-4 if args.model=='BidirectionalJaccard' else 1e-3)
    config=dict(model_name=args.model,dataset=args.dataset,random_seed=args.seed,lr=lr,l2=1e-6,emb_size=64,batch_size=256)
    if args.model=='BidirectionalJaccard':
        config.update(signature_size=args.signature,max_hop=args.hop,max_way=args.way,include_item_side=1,include_user_side=1,mlp_hidden=[64,32])
    elif args.model=='LightGCN':
        config['n_layers']=3
        config['l2']=1e-8
    elif args.model=='POP':
        config={k:v for k,v in config.items() if k in ('model_name','dataset','random_seed')}
    command=[sys.executable,str(ROOT/'src/main.py'),'--path',str(ROOT/'data'),
             '--model_name',args.model,'--dataset',args.dataset,'--random_seed',str(args.seed),
             '--epoch',str(args.epochs),'--early_stop','3','--main_metric','NDCG@5',
             '--num_workers','0','--fast_eval','1','--gpu',' ','--test_before_training','0','--test_epoch','-1',
             '--save_final_results','0','--model_path',str(run/'best.pt'),'--log_file',str(run/'train.log')]
    for key,value in config.items():
        if key not in ('model_name','dataset','random_seed'):
            command.extend(['--'+key,*[str(v) for v in value]] if isinstance(value,list) else ['--'+key,str(value)])
    if args.model=='POP':
        command.extend(['--train','0'])
    if args.dry_run:
        print(json.dumps({'config':config,'command':command},ensure_ascii=False,indent=2))
        return
    run.mkdir(parents=True)
    metadata={'config':config,'epochs_requested':args.epochs,'selection_metric':'NDCG@5',
              'command':command,'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scipy')},
              'data_sha256':{phase:hashlib.sha256((ROOT/'data'/args.dataset/(phase+'.csv')).read_bytes()).hexdigest() for phase in ('train','dev','test')}}
    (run/'best.pt.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    env=os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    env['OMP_NUM_THREADS']='4'
    result=subprocess.run(command,cwd=ROOT/'src',env=env)
    metadata['exit_code']=result.returncode
    if (run/'best.pt').exists():
        metadata['checkpoint_sha256']=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    (run/'best.pt.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Run directory:',run)
    sys.exit(result.returncode)

if __name__=='__main__':
    main()
