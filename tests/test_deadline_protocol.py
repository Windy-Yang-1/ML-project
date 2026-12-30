import itertools
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'review')]
from full_catalog_eval import ranking_metrics,exact_jaccard
from helpers.BaseRunner import BaseRunner
from test_review_validation import model_for
from full_catalog_features import FullCatalogFeatures
from fast_evaluation import evaluation_features

class DeadlineProtocolTests(unittest.TestCase):
    def test_not_caching_negatives_preserves_training_scores(self):
        edges={1:{1,2},2:{1,3},3:{2,4},4:{3},5:{4,5}}
        cached=model_for(edges,cache_training_negatives=1)
        uncached=model_for(edges,cache_training_negatives=0)
        uncached.load_state_dict(cached.state_dict())
        feed={'user_id':torch.tensor([1,2]),'item_id':torch.tensor([[6,1],[3,6]]),
              'target_item_id':torch.tensor([1,3]),'phase':'train'}
        np.testing.assert_array_equal(cached(feed)['prediction'].detach().numpy(),uncached(feed)['prediction'].detach().numpy())
        self.assertIn(('train',1,1,6),cached._feature_cache)
        self.assertNotIn(('train',1,1,6),uncached._feature_cache)

    def test_inverted_signature_counts_equal_candidate_neighborhood_scan(self):
        edges={1:{1,2},2:{1,3},3:{2,4},4:{3},5:{4,5}}
        for family in ['affine','permutation']:
            model=model_for(edges,hash_family=family,compact_signatures=1)
            indexed=FullCatalogFeatures(model)
            for uid in range(1,6):
                for items in [np.asarray([1,2,3,4,5,6,3]),np.arange(1,7)]:
                    np.testing.assert_array_equal(indexed.features(uid,items),evaluation_features(model,uid,items))
            self.assertGreater(indexed.cache_hits,0)

    def test_compact_signatures_preserve_empty_and_nonempty_graph_features(self):
        edges={1:{1,2},2:{1,3},3:{2,4},4:{3},5:{4,5}}
        for family in ['affine','permutation']:
            normal=model_for(edges,hash_family=family)
            compact=model_for(edges,hash_family=family,compact_signatures=1)
            for u in range(1,6):
                for i in range(1,7):
                    np.testing.assert_array_equal(normal._pair_features(u,i,sorted(edges[u])),compact._pair_features(u,i,sorted(edges[u])))
            self.assertEqual(compact.item_signatures[1].dtype,np.uint32)

    def test_explicit_permutations_and_edge_removal(self):
        edges={1:{1,2},2:{1,3},3:{2,4},4:{3},5:{4,5}}
        model=model_for(edges,hash_family='permutation')
        for column in model._hash_permutations.T:
            np.testing.assert_array_equal(np.sort(column),np.arange(model._base_universe))
        for u,items in edges.items():
            for i in items:
                removed={a:set(b) for a,b in edges.items()}
                removed[u].remove(i)
                rebuilt=model_for(removed,hash_family='permutation')
                context=model._edge_exclusion_context(u,i)
                for candidate in range(1,7):
                    np.testing.assert_array_equal(model._pair_features(u,candidate,sorted(removed[u]),context),
                                                  rebuilt._pair_features(u,candidate,sorted(removed[u])))

    def test_multiple_positive_ties_match_enumerated_orders(self):
        scores=np.array([2.,1.,1.,1.,0.])
        relevant=np.array([False,True,False,True,True])
        expected={}
        for order in itertools.permutations([1,2,3]):
            labels=relevant[[0,*order,4]]
            for k in [2,4]:
                expected.setdefault('Recall@'+str(k),[]).append(labels[:k].sum()/relevant.sum())
                gains=labels[:k]/np.log2(np.arange(1,k+1)+1)
                ideal=np.sum(1/np.log2(np.arange(1,min(k,int(relevant.sum()))+1)+1))
                expected.setdefault('NDCG@'+str(k),[]).append(gains.sum()/ideal)
        actual=ranking_metrics(scores,relevant,ks=(2,4))
        for key,values in expected.items():
            self.assertAlmostEqual(actual[key],float(np.mean(values)))

    def test_exact_jaccard_matches_hand_computed_graph(self):
        corpus=SimpleNamespace(n_users=4,n_items=4,train_clicked_set={1:{1,2},2:{1},3:{3}})
        history,jaccard=exact_jaccard(corpus)
        scores=(history.getrow(2)@jaccard).toarray().ravel()
        np.testing.assert_allclose(scores,[0.,1.,.5,0.])

    def test_training_deadline_prevents_processing_next_batch(self):
        model=torch.nn.Linear(1,1)
        model.optimizer=object()
        class Dataset(torch.utils.data.Dataset):
            def __len__(self): return 1
            def __getitem__(self,index): return {}
            def actions_before_epoch(self): pass
            @staticmethod
            def collate_batch(rows): return {}
        data=Dataset()
        data.model=model
        runner=BaseRunner.__new__(BaseRunner)
        runner.batch_size=1
        runner.num_workers=0
        runner.pin_memory=0
        runner.train_deadline=time.time()-1
        with self.assertRaises(TimeoutError):
            runner.fit(data,epoch=1)

if __name__=='__main__':
    unittest.main()
