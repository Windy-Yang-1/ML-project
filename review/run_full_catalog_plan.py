from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'

def launch(dataset,tag,model='checkpoint',checkpoint=None):
    result_file=OUT/f'full_{dataset}_{tag}.json'
    if result_file.exists():
        return
    command=[sys.executable,str(ROOT/'review/full_catalog_eval.py'),'--dataset',dataset,'--tag',tag,'--model',model]
    if checkpoint:
        command.extend(['--checkpoint',str(checkpoint)])
    print('Evaluate',dataset,tag,flush=True)
    with (OUT/f'full_{dataset}_{tag}.log').open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        print('FAILED',tag,flush=True)
    else:
        print('Done',tag,json.loads(result_file.read_text(encoding='utf-8'))['summary'],flush=True)

def main():
    OUT.mkdir(exist_ok=True)
    datasets=['Grocery_and_Gourmet_Food','ML_1MTOPK']
    for dataset in datasets:
        launch(dataset,'pop','POP')
        launch(dataset,'exact_jaccard','Jaccard')
        suffix='amazon' if dataset.startswith('Grocery') else 'ml1m'
        for tag in ['bprmf_'+suffix,'lightgcn_'+suffix]:
            launch(dataset,tag,checkpoint=ROOT/'review/checkpoints'/f'{dataset}_{tag}.pt')
    jobs=json.loads((ROOT/'review/deadline_plan.json').read_text(encoding='utf-8'))['jobs']
    pending=list(jobs)
    while pending:
        for job in list(pending):
            path=ROOT/'runs'/job['run_id']/'best.pt.json'
            if not path.exists():
                continue
            metadata=json.loads(path.read_text(encoding='utf-8'))
            if 'exit_code' not in metadata:
                continue
            pending.remove(job)
            if metadata['exit_code']==0:
                launch(job['dataset'],job['run_id'],checkpoint=path.parent/'best.pt')
        if not pending:
            break
        from datetime import datetime
        if datetime.now().astimezone().isoformat()[:16]>='2026-12-30T22:15':
            print('Cutoff waiting for full-catalog checkpoints',flush=True)
            break
        time.sleep(15)

if __name__=='__main__':
    main()
