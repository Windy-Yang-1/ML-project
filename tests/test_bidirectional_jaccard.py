import unittest
from types import SimpleNamespace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from models.general.BidirectionalJaccard import BidirectionalJaccard


class BidirectionalJaccardTests(unittest.TestCase):
	def setUp(self):
		self.corpus = SimpleNamespace(
			n_users=3,
			n_items=4,
			train_clicked_set={1: {1, 2}, 2: {1}},
		)
		args = SimpleNamespace(
			device=torch.device('cpu'),
			model_path='',
			buffer=0,
			num_neg=1,
			dropout=0.0,
			test_all=0,
			emb_size=4,
			signature_size=32,
			max_hop=2,
			max_way=2,
			mlp_hidden=[],
			include_item_side=1,
			include_user_side=1,
		)
		self.model = BidirectionalJaccard(args, self.corpus)

	def test_training_features_exclude_the_target_edge(self):
		context = self.model._edge_exclusion_context(user_id=1, target_item_id=1)
		train_features = self.model._pair_features(
			uid=1, iid=1, history=[2], edge_context=context
		)
		evaluation_features = self.model._pair_features(
			uid=1, iid=1, history=[1, 2]
		)

		np.testing.assert_array_equal(train_features, np.zeros(4, dtype=np.float32))
		self.assertGreater(evaluation_features[0], 0.0)
		self.assertGreater(evaluation_features[2], 0.0)

	def test_forward_uses_target_item_id_after_candidate_shuffling(self):
		feed_dict = {
			'user_id': torch.tensor([1]),
			'item_id': torch.tensor([[3, 1]]),
			'target_item_id': torch.tensor([1]),
			'phase': 'train',
		}

		self.model(feed_dict)

		positive_features = self.model._feature_cache[('train', 1, 1, 1)]
		np.testing.assert_array_equal(positive_features, np.zeros(4, dtype=np.float32))

	def test_vectorized_edge_exclusion_matches_recursive_reference(self):
		context = self.model._edge_exclusion_context(user_id=1, target_item_id=1)
		for side, node_count in (('item', self.corpus.n_items), ('user', self.corpus.n_users)):
			for hop in (1, 2):
				node_ids = np.arange(node_count, dtype=np.int64)
				vectorized = self.model._edge_excluded_signatures(
					side, node_ids, hop, context
				)
				reference = np.vstack([
					self.model._signature_without_edge(side, int(node_id), hop, context)
					for node_id in node_ids
				])
				np.testing.assert_array_equal(vectorized, reference)


if __name__ == '__main__':
	unittest.main()
