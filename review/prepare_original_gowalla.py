from pathlib import Path
import json
import sys
import io
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'review'))
from original_gowalla_baseline import DataUnpickler,DATA

def main():
    import pandas as pd
    folder=ROOT/'data/Gowalla_BIGCF'
    folder.mkdir(exist_ok=True)
    sources=[]
    for name in ['train','test']:
        source=DATA/(name+'.pkl')
        matrix=DataUnpickler(io.BytesIO(source.read_bytes())).load().tocoo()
        frame=pd.DataFrame({'user_id':matrix.row+1,'item_id':matrix.col+1,'time':0})
        if name=='test':
            frame['neg_items']='[]'
        frame.to_csv(folder/(name+'.csv'),sep='\t',index=False)
        sources.append({'phase':name,'rows':len(frame),'original_shape':list(matrix.shape),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    (folder/'dev.csv').write_text('user_id\titem_id\ttime\tneg_items\n',encoding='utf-8')
    record={'source':'https://github.com/BlueGhostYi/BIGCF/tree/main/data/gowalla','files':sources,
            'conversion':'Only shift IDs by +1 to reserve padding 0; preserve every original train/test pair.',
            'selection':'Fixed six epochs, no validation and no test-based selection; empty dev file intentional.',
            'test_negatives':'Empty placeholders; sampled test evaluation disabled, only full-catalog evaluation is valid.'}
    (folder/'provenance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(record)

if __name__=='__main__':
    main()
