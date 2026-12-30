"""Inspect or resume the exact suspended processes without starting new jobs."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import psutil

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'review/deadline/paused_processes.json'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    record=json.loads(STATE.read_text(encoding='utf-8'))
    cutoff=datetime.fromisoformat('2026-12-30T21:45:00+08:00')
    if args.resume and datetime.now().astimezone()>=cutoff:
        parser.error('Original jobs have fixed wall-clock deadlines. Inspect/replan before resuming after 21:45; processes are left suspended.')
    rows=[]
    for item in reversed(record['processes']):
        row={'pid':item['pid'],'status':'unavailable'}
        try:
            process=psutil.Process(item['pid'])
            if abs(process.create_time()-item['created'])>.02:
                row['status']='PID_reused_not_resumed'
            else:
                row['status']=process.status()
                if args.resume and row['status']==psutil.STATUS_STOPPED:
                    process.resume()
                    row['status']='resumed'
        except psutil.Error as error:
            row['error']=str(error)
        rows.append(row)
    if args.resume:
        record['resume_attempt_local']=datetime.now().astimezone().isoformat()
        record['resume_results']=rows
        STATE.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    inventory=[]
    for meta_path in sorted((ROOT/'runs').glob('deadline_*/best.pt.json')):
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        inventory.append({'run_id':meta_path.parent.name,'completed':meta.get('exit_code')==0,
            'best_weights_saved':(meta_path.parent/'best.pt').exists(),
            'optimizer_rng_epoch_checkpoint_saved':(meta_path.parent/'resume/state.pt').exists()})
    report={'processes':rows,'runs':inventory,'note':'Saved weights alone are not a complete optimizer/RNG training checkpoint.'}
    (ROOT/'review/deadline/recovery_inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
