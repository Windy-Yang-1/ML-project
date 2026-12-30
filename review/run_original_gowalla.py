from pathlib import Path
from datetime import datetime
import json
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'

def main():
    job={'dataset':'Gowalla_BIGCF','epochs':6,'early_stop':0,'emb_size':8,'batch_size':64,'lr':.01,
         'hop':2,'way':4,'signature':256,'hash_family':'permutation','compact_signatures':1,
         'cache_training_negatives':0,'selection_mode':'last','final_test_evaluation':0,
         'seed':0,'run_id':'deadline_gowalla_original_extended_s0'}
    (OUT/'original_gowalla_training_plan.json').write_text(json.dumps({'declared_local':datetime.now().astimezone().isoformat(),'config':job,
        'scope':'Original source train/test preserved; fixed epochs because author validation split not supplied; full-catalog test on frozen 512-user subset.',
        'optional_expansion':'After subset timing, expand to every test user only if the projected runtime fits before 22:15; decision uses time, never metric values.'},indent=2),encoding='utf-8')
    while psutil.virtual_memory().available<2.2*2**30:
        print('Wait for 2.2 GiB free RAM',flush=True)
        time.sleep(15)
        if datetime.now().hour>=19:
            print('Too late to begin original-source training',flush=True)
            return
    remaining=int(datetime.fromisoformat('2026-12-30T22:00:00+08:00').timestamp()-time.time()-600)
    if remaining<300:
        return
    command=[sys.executable,str(ROOT/'run_experiment.py')]
    for key,value in {**job,'train_seconds':remaining}.items():
        command.extend(['--'+key,str(value)])
    with (OUT/(job['run_id']+'.log')).open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    print('Training exit=',result.returncode,flush=True)
    if result.returncode==0:
        with (OUT/'full_gowalla_original_extended.log').open('w',encoding='utf-8') as stream:
                check=subprocess.run([sys.executable,str(ROOT/'review/full_catalog_eval.py'),'--dataset',job['dataset'],'--tag',job['run_id'],'--checkpoint',str(ROOT/'runs'/job['run_id']/'best.pt')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            subset=OUT/f"full_{job['dataset']}_{job['run_id']}.json"
            if check.returncode==0 and subset.exists():
                profile=json.loads(subset.read_text(encoding='utf-8'))
                available=datetime.fromisoformat('2026-12-30T22:15:00+08:00').timestamp()-time.time()
                estimate=profile['seconds']*profile['protocol']['total_test_users']/profile['n_users']*1.25
                if estimate<available:
                    print('Expand original Gowalla to all test users; projected seconds=',estimate,flush=True)
                    with (OUT/'full_gowalla_all.log').open('w',encoding='utf-8') as stream:
                        subprocess.run([sys.executable,str(ROOT/'review/full_catalog_eval.py'),'--dataset',job['dataset'],'--tag',job['run_id']+'_all','--all_users','--eval_seconds',str(int(available)),'--checkpoint',str(ROOT/'runs'/job['run_id']/'best.pt')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)

if __name__=='__main__':
    main()
