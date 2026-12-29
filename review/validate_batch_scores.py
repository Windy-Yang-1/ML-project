from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
import tie_aware_eval as T
from fast_evaluation import evaluation_features

def main():
    torch.set_num_threads(4)
    dataset='Grocery_and_Gourmet_Food'
    model,_,_=T.build_model(str(ROOT/'review/checkpoints/Grocery_and_Gourmet_Food_hop1.pt'),T.load_corpus(dataset))
    corpus=T.load_corpus(dataset)
    selected=np.sort(np.random.default_rng(19).choice(len(corpus.data_df['test']),size=512,replace=False))
    saved=np.load(ROOT/'review/reevaluation/preds_Grocery_and_Gourmet_Food_hop1.npy')
    maximum=0.
    different=0
    rescored=[]
    for start in range(0,len(selected),64):
        idx=selected[start:start+64]
        frame=corpus.data_df['test'].iloc[idx]
        users=frame['user_id'].to_numpy()
        items=np.array([[row.item_id,*row.neg_items] for row in frame.itertuples()],dtype=np.int64)
        for u,ids in zip(users,items):
            batched=evaluation_features(model,int(u),ids)
            scalar=np.stack([model._pair_features(int(u),int(i),sorted(model.user_neighbors[int(u)])) for i in ids])
            np.testing.assert_array_equal(batched,scalar)
        feed={'user_id':torch.tensor(users),'item_id':torch.tensor(items),'phase':'test'}
        with torch.no_grad():
            predictions=model(feed)['prediction'].numpy()
        difference=float(np.abs(predictions-saved[idx]).max())
        maximum=max(maximum,difference)
        different+=int((predictions!=saved[idx]).sum())
        rescored.append(predictions)
        np.testing.assert_allclose(predictions,saved[idx],atol=2e-7,rtol=1e-6)
    current=T.tie_metrics(np.concatenate(rescored))
    previous=T.tie_metrics(saved[selected])
    result={'checkpoint':'Grocery_and_Gourmet_Food_hop1','users':512,'candidate_pairs':51200,
            'features_exactly_equal':True,'scores_within_float32_tolerance':True,'different_score_positions':different,
            'max_score_difference':maximum,'HR5_expected_original_batch':previous['HR@5']['expected'],
            'HR5_expected_regrouped_batch':current['HR@5']['expected'],
            'note':'Regrouping rows into batches can change float32 rounding and exact tie groups despite identical features.'}
    (ROOT/'review/batch_score_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)

if __name__=='__main__':
    main()
