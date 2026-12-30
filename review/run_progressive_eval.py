"""Expand fixed checkpoints to all users when timing and RAM permit.

Expansion decisions use only time/coverage, never observed metric values.
"""
from pathlib import Path
from datetime import datetime
import json
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'
CUTOFF=datetime.fromisoformat('2026-12-30T22:15:00+08:00').timestamp()

def launch(dataset,tag,checkpoint=None,model='checkpoint'):
    output=OUT/f'full_{dataset}_{tag}.json'
    if output.exists():
        return True
    while psutil.virtual_memory().available<1.2*2**30:
        if time.time()>=CUTOFF-300:
            return False
        time.sleep(10)
    command=[sys.executable,str(ROOT/'review/full_catalog_eval.py'),'--dataset',dataset,'--tag',tag,'--model',model,
             '--all_users','--eval_seconds',str(max(1,int(CUTOFF-time.time())))]
    if checkpoint:
        command.extend(['--checkpoint',str(checkpoint)])
    print('ALL USERS',dataset,tag,flush=True)
    with (OUT/f'all_{dataset}_{tag}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    print('DONE',tag,result.returncode,flush=True)
    return result.returncode==0

def main():
    declaration={'created_local':datetime.now().astimezone().isoformat(),'cutoff_local':'2026-12-30T22:15:00+08:00',
        'cohort_expansion':'Every original test user, conditional only on projected runtime and RAM availability.',
        'amazon_models':['POP','exact Jaccard','retained BPRMF','retained LightGCN','permutation extended seed0','permutation naive seed0'],
        'gowalla_model':'Original source extended seed0; full test users if 512-user timing projects within remaining time.'}
    (OUT/'progressive_evaluation_plan.json').write_text(json.dumps(declaration,indent=2),encoding='utf-8')
    completed=set()
    while time.time()<CUTOFF-300:
        amazon=OUT/'full_Grocery_and_Gourmet_Food_deadline_amazon_permutation_extended_s0.json'
        if 'amazon' not in completed and amazon.exists():
            profile=json.loads(amazon.read_text(encoding='utf-8'))
            estimate=profile['seconds']*profile['protocol']['total_test_users']/profile['n_users']*2.5+600
            if estimate<CUTOFF-time.time():
                dataset='Grocery_and_Gourmet_Food'
                launch(dataset,'pop_all',model='POP')
                launch(dataset,'exact_jaccard_all',model='Jaccard')
                for tag in ['bprmf_amazon','lightgcn_amazon']:
                    launch(dataset,tag+'_all',ROOT/'review/checkpoints'/f'{dataset}_{tag}.pt')
                for name in ['deadline_amazon_permutation_extended_s0','deadline_amazon_permutation_naive_s0']:
                    meta=ROOT/'runs'/name/'best.pt.json'
                    while time.time()<CUTOFF-300:
                        if meta.exists() and json.loads(meta.read_text(encoding='utf-8')).get('exit_code')==0:
                            launch(dataset,name+'_all',meta.parent/'best.pt')
                            break
                        time.sleep(10)
            completed.add('amazon')
        original=OUT/'full_Gowalla_BIGCF_deadline_gowalla_original_extended_s0.json'
        if 'gowalla' not in completed and original.exists():
            profile=json.loads(original.read_text(encoding='utf-8'))
            estimate=profile['seconds']*profile['protocol']['total_test_users']/profile['n_users']*1.25
            if estimate<CUTOFF-time.time():
                name='deadline_gowalla_original_extended_s0'
                launch('Gowalla_BIGCF',name+'_all',ROOT/'runs'/name/'best.pt')
            completed.add('gowalla')
        if completed=={'amazon','gowalla'}:
            break
        time.sleep(10)

if __name__=='__main__':
    main()
