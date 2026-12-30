"""Audit the paper-cited BIGCF Gowalla split and run exact item Jaccard.

No fitting or test-set hyperparameter selection. Test split is used once for
all-catalog ranking. This reproduces a first-order baseline, not the paper's
trained extended model. Deserialization permits only sparse/NumPy data types.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import pickle
import sys
import time
import urllib.request
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review/deadline'
DATA=ROOT.parent/'tmp/original_gowalla'
sys.path.insert(0,str(ROOT/'review'))
from full_catalog_eval import ranking_metrics

class DataUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('scipy.sparse.coo','coo_matrix'):sp.coo_matrix,
                 ('scipy.sparse._coo','coo_matrix'):sp.coo_matrix,
                 ('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                 ('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                 ('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype}
        if (module,name) not in allowed:
            raise pickle.UnpicklingError(f'Unapproved data constructor: {module}.{name}')
        return allowed[module,name]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download_only',action='store_true')
    args=parser.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True)
    sources=[]
    for name in ['train.pkl','test.pkl']:
        url='https://raw.githubusercontent.com/BlueGhostYi/BIGCF/main/data/gowalla/'+name
        path=DATA/name
        if not path.exists():
            with urllib.request.urlopen(url,timeout=60) as source:
                content=source.read()
            path.write_bytes(content)
        sources.append({'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
    (OUT/'original_gowalla_sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    if args.download_only:
        print(json.dumps(sources,indent=2))
        return
    start=time.perf_counter()
    train=DataUnpickler(io.BytesIO((DATA/'train.pkl').read_bytes())).load().tocsr().astype(np.float32)
    test=DataUnpickler(io.BytesIO((DATA/'test.pkl').read_bytes())).load().tocsr().astype(np.float32)
    train.sum_duplicates();test.sum_duplicates()
    train.data[:]=1.;test.data[:]=1.
    stats={'users':train.shape[0],'items':train.shape[1],'train_edges':train.nnz,'test_edges':test.nnz,
           'train_test_overlap':int(train.multiply(test).nnz),'paper_table2':{'users':50821,'items':57440,'interactions':1172425}}
    print('Dataset audit',stats,flush=True)
    if train.shape!=(50821,57440) or train.nnz!=1172425 or stats['train_test_overlap']:
        (OUT/'original_gowalla_audit.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
        raise ValueError('Source split does not match expected paper statistics; do not label it a matched original-data run.')
    degree=np.asarray(train.sum(axis=0)).ravel()
    similarity=(train.T@train).tocoo()
    similarity.data/=degree[similarity.row]+degree[similarity.col]-similarity.data
    similarity=similarity.tocsr()
    print('Jaccard nnz=',similarity.nnz,flush=True)
    rows=[]
    for uid in range(train.shape[0]):
        relevant_items=test.indices[test.indptr[uid]:test.indptr[uid+1]]
        if not len(relevant_items):
            continue
        history=train.getrow(uid)
        candidates=np.ones(train.shape[1],dtype=bool)
        candidates[history.indices]=False
        scores=np.asarray((history@similarity).toarray()).ravel()/max(history.nnz,1)
        relevant=np.zeros(train.shape[1],dtype=bool)
        relevant[relevant_items]=True
        metric=ranking_metrics(scores[candidates],relevant[candidates])
        rows.append({'user_id':uid,**metric})
        if len(rows)%2000==0:
            print('users=',len(rows),'seconds=',round(time.perf_counter()-start,1),flush=True)
    result={'dataset_audit':stats,'sources':sources,'n_test_users':len(rows),
        'protocol':'Original source train/test, all catalogue items except train positives, uniform expected exact ties, user macro Recall/NDCG.',
        'method':'Exact first-order item-Jaccard mean; no trainable parameters',
        'summary':{key:float(np.mean([r[key] for r in rows])) for key in ['Recall@20','Recall@40','NDCG@20','NDCG@40']},
        'paper_table3_one_hop':{'Recall@20':.1930,'Recall@40':.2736,'NDCG@20':.1135,'NDCG@40':.1352},
        'seconds':time.perf_counter()-start,'per_user':rows}
    (OUT/'original_gowalla_exact_jaccard.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result['summary'],'seconds=',result['seconds'],flush=True)

if __name__=='__main__':
    main()
