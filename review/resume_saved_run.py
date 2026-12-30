"""Resume a disk epoch checkpoint using its original recorded configuration."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--train_seconds',type=int,default=0)
    parser.add_argument('--dry_run',action='store_true')
    args=parser.parse_args()
    run=Path(args.run).resolve()
    meta_path=run/'best.pt.json'
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    state=run/'resume/state.pt'
    if not state.exists():
        parser.error('No full epoch checkpoint exists. A best.pt weight file alone cannot restore Adam/RNG state. Keep the suspended process for exact in-memory continuation.')
    dataset=meta['config']['dataset']
    for phase,expected in meta['data_sha256'].items():
        actual=hashlib.sha256((ROOT/'data'/dataset/(phase+'.csv')).read_bytes()).hexdigest()
        if actual!=expected:
            parser.error('Dataset hash changed: '+phase)
    command=list(meta['command'])
    command[0]=sys.executable
    command[1]=str(ROOT/'src/main.py')
    def setarg(key,value):
        flag='--'+key
        if flag in command:
            command[command.index(flag)+1]=str(value)
        else:
            command.extend([flag,str(value)])
    for key,value in {'path':ROOT/'data','model_path':run/'best.pt','log_file':run/'train.log','resume_dir':run/'resume',
                      'train_seconds':args.train_seconds}.items():
        setarg(key,value)
    if args.epochs is not None:
        setarg('epoch',args.epochs)
    if args.dry_run:
        print(json.dumps({'checkpoint':str(state),'command':command},ensure_ascii=False,indent=2))
        return
    env=os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    env['OMP_NUM_THREADS']='4'
    result=subprocess.run(command,cwd=ROOT/'src',env=env)
    meta.setdefault('resumptions',[]).append({'command':command,'exit_code':result.returncode})
    meta['exit_code']=result.returncode
    log=(run/'train.log').read_text(encoding='utf-8',errors='replace')
    values=re.findall(r'Epoch\s+(\d+)\s+loss=',log)
    meta['epochs_completed']=max(map(int,values),default=0)
    if (run/'best.pt').exists():
        meta['checkpoint_sha256']=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    sys.exit(result.returncode)

if __name__=='__main__':
    main()
