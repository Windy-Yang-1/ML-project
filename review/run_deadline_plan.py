from pathlib import Path
from datetime import datetime
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'

def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((ROOT/'review/deadline_plan.json').read_text(encoding='utf-8'))
    cutoff=datetime.fromisoformat(plan['training_cutoff_local']).timestamp()
    status=[]
    for job in plan['jobs']:
        info=ROOT/'runs'/job['run_id']/'best.pt.json'
        if info.exists():
            previous=json.loads(info.read_text(encoding='utf-8'))
            if previous.get('exit_code')==0:
                status.append({'job':job['run_id'],'status':'already_completed'})
                continue
            raise ValueError('Existing unfinished run: '+job['run_id'])
        remaining=int(cutoff-time.time()-300)
        if remaining<300:
            status.append({'job':job['run_id'],'status':'not_started_due_to_cutoff'})
            break
        command=[sys.executable,str(ROOT/'run_experiment.py')]
        for key,value in {**plan['common'],**job,'train_seconds':remaining}.items():
            command.extend(['--'+key,str(value)])
        print('Starting',job['run_id'],datetime.now().astimezone().isoformat(),flush=True)
        env=os.environ.copy()
        env['PYTHONIOENCODING']='utf-8'
        with (OUT/(job['run_id']+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        metadata=json.loads(info.read_text(encoding='utf-8')) if info.exists() else {}
        status.append({'job':job['run_id'],'exit_code':result.returncode,'metadata':metadata})
        (OUT/'progress.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Finished',job['run_id'],'exit=',result.returncode,'epochs=',metadata.get('epochs_completed'),flush=True)
    (OUT/'progress.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
