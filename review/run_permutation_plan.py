from pathlib import Path
from datetime import datetime
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'

def main():
    common=json.loads((ROOT/'review/deadline_plan.json').read_text(encoding='utf-8'))['common']
    jobs=[{'run_id':'deadline_amazon_permutation_extended_s0','dataset':'Grocery_and_Gourmet_Food','hop':2,'way':3,'signature':256,'hash_family':'permutation'},
          {'run_id':'deadline_amazon_permutation_naive_s0','dataset':'Grocery_and_Gourmet_Food','hop':1,'way':2,'signature':256,'hash_family':'permutation'}]
    (OUT/'permutation_plan.json').write_text(json.dumps({'declared_local':datetime.now().astimezone().isoformat(),'common':common,'jobs':jobs},ensure_ascii=False,indent=2),encoding='utf-8')
    for job in jobs:
        cutoff=datetime.fromisoformat('2026-12-30T22:00:00+08:00').timestamp()
        remaining=int(cutoff-time.time()-300)
        if remaining<300:
            break
        command=[sys.executable,str(ROOT/'run_experiment.py')]
        for key,value in {**common,**job,'train_seconds':remaining}.items():
            command.extend(['--'+key,str(value)])
        print('Starting',job['run_id'],flush=True)
        with (OUT/(job['run_id']+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        print('Finished',job['run_id'],result.returncode,flush=True)
        if result.returncode==0:
            tag=job['run_id']
            with (OUT/('full_'+tag+'.log')).open('w',encoding='utf-8') as log:
                subprocess.run([sys.executable,str(ROOT/'review/full_catalog_eval.py'),'--dataset',job['dataset'],'--tag',tag,'--checkpoint',str(ROOT/'runs'/tag/'best.pt')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)

if __name__=='__main__':
    main()
