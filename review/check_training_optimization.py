from pathlib import Path
from types import MethodType,SimpleNamespace
import importlib.util
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
import numpy as np
import torch
import tie_aware_eval as T
from models.general.BidirectionalJaccard import BidirectionalJaccard

def main():
    torch.set_num_threads(4)
    source=ROOT/'review/archive/BidirectionalJaccard_original.py'
    spec=importlib.util.spec_from_file_location('original_bj',source)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    corpus=T.load_corpus('ML_1MTOPK')
    args=SimpleNamespace(device=torch.device('cpu'),model_path='',buffer=0,num_neg=1,dropout=0.,test_all=0,emb_size=64,
        signature_size=128,max_hop=2,max_way=2,mlp_hidden=[64,32],include_item_side=1,include_user_side=1)
    model=BidirectionalJaccard(args,corpus)
    rows=corpus.data_df['train'].sample(n=64,random_state=11)
    def extract():
        output=[]
        for row in rows.itertuples():
            uid,iid=int(row.user_id),int(row.item_id)
            context=model._edge_exclusion_context(uid,iid)
            history=sorted(model.user_neighbors[uid]-{iid})
            negative=next(i for i in range(1,model.item_num) if i not in model.user_neighbors[uid])
            output.extend([model._pair_features(uid,candidate,history,context) for candidate in (iid,negative)])
        return np.stack(output)
    start=time.perf_counter()
    actual=extract()
    optimized=time.perf_counter()-start
    model._edge_excluded_signatures=MethodType(old.BidirectionalJaccard._edge_excluded_signatures,model)
    start=time.perf_counter()
    expected=extract()
    original=time.perf_counter()-start
    np.testing.assert_array_equal(actual,expected)
    result={'dataset':'ML_1MTOPK','training_pairs':len(actual),'exact_feature_equality':True,
            'original_seconds':original,'optimized_seconds':optimized,'speedup':original/optimized}
    (ROOT/'review/training_optimization.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)

if __name__=='__main__':
    main()
