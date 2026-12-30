import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
from models.general.BidirectionalJaccard import BidirectionalJaccard
from fast_evaluation import evaluation_features
from tie_aware_eval import tie_metrics

def model_for(edges,hop=2,way=3,hash_family='affine',compact_signatures=0,cache_training_negatives=1):
    corpus=SimpleNamespace(n_users=6,n_items=7,train_clicked_set=edges)
    args=SimpleNamespace(device=torch.device('cpu'),model_path='',buffer=0,num_neg=1,
        dropout=0.,test_all=0,emb_size=4,signature_size=32,max_hop=hop,max_way=way,
        mlp_hidden=[],include_item_side=1,include_user_side=1,hash_family=hash_family,compact_signatures=compact_signatures,cache_training_negatives=cache_training_negatives)
    return BidirectionalJaccard(args,corpus)

class ReviewValidationTests(unittest.TestCase):
    def test_edge_exclusion_matches_graph_rebuilt_without_edge(self):
        rng=np.random.default_rng(8)
        for trial in range(4):
            edges={u:set(np.flatnonzero(rng.random(6)<0.5)+1) for u in range(1,6)}
            model=model_for(edges)
            for u,items in edges.items():
                for i in items:
                    removed={v:set(j) for v,j in edges.items()}
                    removed[u].remove(i)
                    rebuilt=model_for(removed)
                    ctx=model._edge_exclusion_context(u,i)
                    for candidate in range(1,7):
                        actual=model._pair_features(u,candidate,sorted(removed[u]),ctx)
                        expected=rebuilt._pair_features(u,candidate,sorted(removed[u]))
                        np.testing.assert_allclose(actual,expected,atol=0,rtol=0)

    def test_batched_features_equal_scalar_on_sparse_graph(self):
        model=model_for({1:{1,2},2:{1,3,4},3:{2,3},4:set(),5:{5}})
        for user in range(1,6):
            items=np.array([1,2,3,4,5,6,2])
            actual=evaluation_features(model,user,items)
            expected=np.stack([model._pair_features(user,int(i),sorted(model.user_neighbors[user])) for i in items])
            np.testing.assert_array_equal(actual,expected)

    def test_tie_expectation_matches_exhaustive_rank_average(self):
        pred=np.array([[1.,1.,1.,2.],[3.,1.,2.,0.]])
        result=tie_metrics(pred,ks=(2,))
        expected_hr=(1/3+1)/2
        expected_ndcg=((1/np.log2(3))/3+1)/2
        self.assertAlmostEqual(result['HR@2']['expected'],expected_hr)
        self.assertAlmostEqual(result['NDCG@2']['expected'],expected_ndcg)

if __name__=='__main__':
    unittest.main()
