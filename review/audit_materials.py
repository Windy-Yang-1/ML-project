"""Audit dataset/provenance without training or changing source results."""
from pathlib import Path
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import json
import re
import os

ROOT = Path(__file__).resolve().parents[1]
if os.name == 'nt' and not str(ROOT).startswith('\\\\?\\'):
    ROOT = Path('\\\\?\\' + str(ROOT))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit_dataset(name):
    frames, history, all_positive = {}, defaultdict(set), defaultdict(set)
    for phase in ('train', 'dev', 'test'):
        path = ROOT / 'data' / name / (phase + '.csv')
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        frames[phase] = rows
        for row in rows:
            uid, iid = int(row['user_id']), int(row['item_id'])
            all_positive[uid].add(iid)
            if phase == 'train':
                history[uid].add(iid)
    output = {'phases': {}}
    for phase, rows in frames.items():
        pairs = [(int(r['user_id']), int(r['item_id'])) for r in rows]
        result = {
            'rows': len(rows), 'users': len({p[0] for p in pairs}),
            'items': len({p[1] for p in pairs}),
            'duplicate_positive_rows': len(pairs)-len(set(pairs)),
            'min_time': min(int(float(r['time'])) for r in rows),
            'max_time': max(int(float(r['time'])) for r in rows),
            'sha256': digest(ROOT/'data'/name/(phase+'.csv')),
        }
        if phase != 'train':
            counts, issues = Counter(), Counter()
            user_rows = Counter(p[0] for p in pairs)
            for row in rows:
                uid, iid = int(row['user_id']), int(row['item_id'])
                negatives = ast.literal_eval(row['neg_items'])
                counts[len(negatives)] += 1
                issues['negative_duplicates'] += len(negatives)-len(set(negatives))
                issues['positive_in_negatives'] += iid in negatives
                issues['known_positive_in_negatives'] += len(set(negatives) & all_positive[uid])
                issues['positive_seen_in_train'] += iid in history[uid]
                issues['cold_users'] += uid not in history
            result.update(negative_counts=dict(counts), issues=dict(issues),
                          max_instances_per_user=max(user_rows.values()))
        output['phases'][phase] = result
    output['total_users'] = len(all_positive)
    output['total_items'] = len(set().union(*all_positive.values()))
    output['train_unique_pairs'] = sum(map(len, history.values()))
    output['density'] = output['train_unique_pairs']/(output['total_users']*output['total_items'])
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        pa = {(int(r['user_id']),int(r['item_id'])) for r in frames[a]}
        pb = {(int(r['user_id']),int(r['item_id'])) for r in frames[b]}
        output[a+'_'+b+'_positive_overlap'] = len(pa & pb)
    return output

def main():
    datasets={name:audit_dataset(name) for name in ('Grocery_and_Gourmet_Food','ML_1MTOPK')}
    provenance=[]
    retained={}
    manifest=ROOT/'review/checkpoint_manifest.json'
    if manifest.exists():
        retained={r['source_filename']:r['file'] for r in json.loads(manifest.read_text(encoding='utf-8'))['available']}
    for path in sorted((ROOT/'analysis').glob('tie_aware_*.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        if 'checkpoint' not in data:
            continue
        model_name=data['config'].get('model_name',data['checkpoint'].split('__')[0])
        checkpoint=ROOT/'model'/model_name/data['checkpoint']
        original_present=checkpoint.exists()
        if not original_present and data['checkpoint'] in retained:
            checkpoint=ROOT/retained[data['checkpoint']]
        provenance.append({'analysis':path.name, 'checkpoint':data['checkpoint'],
                           'checkpoint_present':checkpoint.exists(),
                           'original_named_checkpoint_present':original_present,
                           'stored_checkpoint':str(checkpoint.relative_to(ROOT)),
                           'historical_HR5_expected':data['HR@5']['expected'],
                           'sha256':digest(checkpoint) if checkpoint.exists() else None})
    result={'datasets':datasets,'provenance':provenance}
    (ROOT/'review/material_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,data in datasets.items():
        print(name, json.dumps(data,ensure_ascii=False))
    print('Provenance entries:',len(provenance),'missing:',sum(not p['checkpoint_present'] for p in provenance))
    by_file=defaultdict(list)
    for row in provenance:
        by_file[row['checkpoint']].append((row['analysis'],row['historical_HR5_expected']))
    print('Reused checkpoint names:',{k:v for k,v in by_file.items() if len(v)>1})

if __name__=='__main__':
    main()
