from pathlib import Path
from datetime import datetime
import json
import os
import psutil

ROOT=Path(__file__).resolve().parents[1]
NAMES={'run_deadline_plan.py','run_full_catalog_plan.py','run_permutation_plan.py',
       'run_original_gowalla.py','run_progressive_eval.py','profile_catalog_engine.py'}

def main():
    roots=[]
    for process in psutil.process_iter(['pid','name','cmdline','create_time']):
        if process.pid==os.getpid() or 'python' not in (process.info['name'] or '').lower():
            continue
        command=process.info['cmdline'] or []
        if any(Path(token).name.lower() in NAMES for token in command[1:]):
            roots.append(process)
    saved={}
    failures=[]
    for root in roots:
        try:
            root.suspend()
            saved[root.pid]={'pid':root.pid,'created':root.create_time(),'command':root.cmdline()}
        except psutil.Error as error:
            failures.append({'pid':root.pid,'error':str(error)})
    descendants={}
    for root in roots:
        try:
            for child in root.children(recursive=True):
                descendants[child.pid]=child
        except psutil.Error:
            pass
    for child in descendants.values():
        if child.pid in saved:
            continue
        try:
            child.suspend()
            saved[child.pid]={'pid':child.pid,'created':child.create_time(),'command':child.cmdline()}
        except psutil.Error as error:
            failures.append({'pid':child.pid,'error':str(error)})
    path=ROOT/'review/deadline/paused_processes.json'
    record={'paused_local':datetime.now().astimezone().isoformat(),'processes':list(saved.values()),'failures':failures}
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'suspended_processes':len(saved),'failures':failures,'state_file':str(path)},ensure_ascii=False))

if __name__=='__main__':
    main()
