# -*- coding: UTF-8 -*-

import numpy as np
import torch
import torch.nn as nn

from models.BaseModel import GeneralModel


class BidirectionalJaccard(GeneralModel):
	reader = 'BaseReader'
	runner = 'BaseRunner'
	class Dataset(GeneralModel.Dataset):
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			feed_dict['target_item_id'] = int(self.data['item_id'][index])
			return feed_dict

	extra_log_args = [
		'emb_size', 'signature_size', 'max_hop', 'max_way',
		'include_item_side', 'include_user_side', 'batch_size'
	]

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of trainable user embeddings.')
		parser.add_argument('--signature_size', type=int, default=32,
							help='Number of independent MinHash permutations.')
		parser.add_argument('--hash_family', choices=['affine', 'permutation'], default='affine',
							help='Legacy affine hashes or explicit independent random permutations.')
		parser.add_argument('--compact_signatures', type=int, default=0)
		parser.add_argument('--cache_training_negatives', type=int, default=1)
		parser.add_argument('--max_hop', type=int, default=2,
							help='Maximum neighborhood hop.')
		parser.add_argument('--max_way', type=int, default=3,
							help='Maximum number of items or users per group.')
		parser.add_argument('--mlp_hidden', type=int, nargs='+', default=[64, 32],
							help='MLP hidden dimensions.')
		parser.add_argument('--include_item_side', type=int, default=1,
							help='Include item-side similarity features.')
		parser.add_argument('--include_user_side', type=int, default=1,
							help='Include user-side similarity features.')
		parser = GeneralModel.parse_model_args(parser)
		return parser

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.signature_size = args.signature_size
		self.hash_family = getattr(args, 'hash_family', 'affine')
		self.compact_signatures = bool(getattr(args, 'compact_signatures', 0))
		self.cache_training_negatives = bool(getattr(args, 'cache_training_negatives', 1))
		self.max_hop = args.max_hop
		self.max_way = args.max_way
		self.mlp_hidden = args.mlp_hidden
		self.include_item_side = args.include_item_side
		self.include_user_side = args.include_user_side
		self.train_clicked_set = corpus.train_clicked_set
		self._feature_cache = {}

		self.user_neighbors = [
			set(corpus.train_clicked_set.get(uid, set()))
			for uid in range(self.user_num)
		]
		self.item_neighbors = [set() for _ in range(self.item_num)]
		for uid, items in enumerate(self.user_neighbors):
			for iid in items:
				self.item_neighbors[iid].add(uid)

		self._hash_prime = 2147483647
		self._base_universe = max(self.user_num, self.item_num)
		rng = np.random.default_rng(2026)
		self._hash_coefficients = rng.integers(
			1, self._hash_prime, size=(2, self.signature_size), dtype=np.int64
		)
		if self.hash_family == 'permutation':
			permutation_rng = np.random.default_rng(2026)
			self._hash_permutations = np.column_stack([
				permutation_rng.permutation(self._base_universe)
				for _ in range(self.signature_size)
			])
		(
			self.item_signatures,
			self.user_signatures,
			self._item_signature_second,
			self._user_signature_second,
			self._item_signature_argmin,
			self._user_signature_argmin,
		) = self._build_signatures()

		active_sides = int(bool(self.include_item_side)) + int(bool(self.include_user_side))
		feature_size = active_sides * self.max_hop * (self.max_way - 1) + self.emb_size
		layers = []
		input_size = feature_size
		for hidden_size in self.mlp_hidden:
			layers.extend([nn.Linear(input_size, hidden_size), nn.ReLU()])
			input_size = hidden_size
		layers.append(nn.Linear(input_size, 1))
		self.mlp = nn.Sequential(*layers)
		self.user_embeddings = nn.Embedding(self.user_num, self.emb_size)
		self.apply(self.init_weights)

	def _hash_ids(self, node_ids):
		node_ids = np.asarray(list(node_ids), dtype=np.int64)
		if len(node_ids) == 0:
			return np.full(
				self.signature_size,
				self._base_universe + self._hash_prime,
				dtype=np.int64,
			)
		return self._hash_values(node_ids).min(axis=0)

	def _hash_values(self, node_ids):
		node_ids = np.asarray(list(node_ids), dtype=np.int64)
		if len(node_ids) == 0:
			return np.empty((0, self.signature_size), dtype=np.int64)
		if getattr(self, 'hash_family', 'affine') == 'permutation':
			return self._hash_permutations[node_ids]
		hashes = (
			self._hash_coefficients[0][:, None] * node_ids[None, :]
			+ self._hash_coefficients[1][:, None]
		) % self._hash_prime
		return hashes.T

	def _signature_stats(self, values, neighbor_ids, empty_value):
		neighbor_ids = np.asarray(list(neighbor_ids), dtype=np.int64)
		if len(neighbor_ids) == 0:
			empty = np.full(self.signature_size, empty_value, dtype=np.int64)
			if getattr(self, 'compact_signatures', False):
				return empty.astype(np.uint32), empty.astype(np.uint32), np.full(self.signature_size, -1, dtype=np.int32)
			return empty, empty.copy(), np.full(self.signature_size, -1, dtype=np.int64)

		minimum_indices = values.argmin(axis=0)
		minimum = values[minimum_indices, np.arange(self.signature_size)]
		argmin_ids = neighbor_ids[minimum_indices]
		if len(neighbor_ids) == 1:
			second = np.full(self.signature_size, empty_value, dtype=np.int64)
		else:
			without_minimum = values.copy()
			without_minimum[minimum_indices, np.arange(self.signature_size)] = np.iinfo(values.dtype).max
			second = without_minimum.min(axis=0)
		if getattr(self, 'compact_signatures', False):
			return minimum.astype(np.uint32), second.astype(np.uint32), argmin_ids.astype(np.int32)
		return minimum, second, argmin_ids

	def _build_signatures(self):
		item_signatures = {}
		user_signatures = {}
		item_second = {}
		user_second = {}
		item_argmin = {}
		user_argmin = {}

		item_stats = [
			self._signature_stats(
				self._hash_values(neighbors),
				neighbors,
				self._base_universe + self._hash_prime,
			)
			for neighbors in self.item_neighbors
		]
		user_stats = [
			self._signature_stats(
				self._hash_values(neighbors),
				neighbors,
				self._base_universe + self._hash_prime,
			)
			for neighbors in self.user_neighbors
		]
		item_signatures[1] = np.vstack([stats[0] for stats in item_stats])
		item_second[1] = np.vstack([stats[1] for stats in item_stats])
		item_argmin[1] = np.vstack([stats[2] for stats in item_stats])
		user_signatures[1] = np.vstack([stats[0] for stats in user_stats])
		user_second[1] = np.vstack([stats[1] for stats in user_stats])
		user_argmin[1] = np.vstack([stats[2] for stats in user_stats])

		for hop in range(2, self.max_hop + 1):
			item_stats = [
				self._signature_stats(
					user_signatures[hop - 1][np.asarray(list(neighbors), dtype=np.int64)],
					neighbors,
					self._hash_prime,
				)
				for neighbors in self.item_neighbors
			]
			user_stats = [
				self._signature_stats(
					item_signatures[hop - 1][np.asarray(list(neighbors), dtype=np.int64)],
					neighbors,
					self._hash_prime,
				)
				for neighbors in self.user_neighbors
			]
			item_signatures[hop] = np.vstack([stats[0] for stats in item_stats])
			item_second[hop] = np.vstack([stats[1] for stats in item_stats])
			item_argmin[hop] = np.vstack([stats[2] for stats in item_stats])
			user_signatures[hop] = np.vstack([stats[0] for stats in user_stats])
			user_second[hop] = np.vstack([stats[1] for stats in user_stats])
			user_argmin[hop] = np.vstack([stats[2] for stats in user_stats])
		return (
			item_signatures,
			user_signatures,
			item_second,
			user_second,
			item_argmin,
			user_argmin,
		)

	def _edge_exclusion_context(self, user_id, target_item_id):
		affected_items = [set() for _ in range(self.max_hop + 1)]
		affected_users = [set() for _ in range(self.max_hop + 1)]
		affected_items[1].add(target_item_id)
		affected_users[1].add(user_id)

		for hop in range(2, self.max_hop + 1):
			affected_items[hop].add(target_item_id)
			for affected_user in affected_users[hop - 1]:
				affected_items[hop].update(self.user_neighbors[affected_user])

			affected_users[hop].add(user_id)
			for affected_item in affected_items[hop - 1]:
				affected_users[hop].update(self.item_neighbors[affected_item])

		return {
			'user_id': user_id,
			'target_item_id': target_item_id,
			'affected_items': affected_items,
			'affected_users': affected_users,
			'signature_cache': {},
		}

	def _signature_without_edge(self, side, node_id, hop, context):
		signatures = self.item_signatures if side == 'item' else self.user_signatures
		affected = context['affected_items' if side == 'item' else 'affected_users'][hop]
		if node_id not in affected:
			return signatures[hop][node_id]

		cache_key = (side, node_id, hop)
		if cache_key in context['signature_cache']:
			return context['signature_cache'][cache_key]

		if side == 'item':
			neighbors = self.item_neighbors[node_id]
			if node_id == context['target_item_id']:
				neighbors = neighbors - {context['user_id']}
			next_side = 'user'
		else:
			neighbors = self.user_neighbors[node_id]
			if node_id == context['user_id']:
				neighbors = neighbors - {context['target_item_id']}
			next_side = 'item'

		if hop == 1:
			signature = self._hash_ids(neighbors)
		elif not neighbors:
			signature = np.full(
				self.signature_size, self._hash_prime, dtype=np.int64
			)
		else:
			child_signatures = np.vstack([
				self._signature_without_edge(next_side, neighbor, hop - 1, context)
				for neighbor in neighbors
			])
			signature = child_signatures.min(axis=0)

		context['signature_cache'][cache_key] = signature
		return signature

	def _drop_neighbor_signature(self, side, node_id, neighbor_id, hop):
		if side == 'item':
			signatures = self.item_signatures
			second = self._item_signature_second
			argmin = self._item_signature_argmin
		else:
			signatures = self.user_signatures
			second = self._user_signature_second
			argmin = self._user_signature_argmin
		return np.where(
			argmin[hop][node_id] == neighbor_id,
			second[hop][node_id],
			signatures[hop][node_id],
		)

	def _edge_excluded_signatures(self, side, node_ids, hop, context):
		node_ids = np.asarray(list(node_ids), dtype=np.int64)
		signatures = self.item_signatures if side == 'item' else self.user_signatures
		if len(node_ids) == 0:
			return np.empty((0, self.signature_size), dtype=np.int64)
		if hop > 2:
			return np.vstack([
				self._signature_without_edge(side, int(node_id), hop, context)
				for node_id in node_ids
			])

		result = signatures[hop][node_ids].copy()
		user_id = context['user_id']
		target_item_id = context['target_item_id']
		if hop == 1:
			endpoint_id = target_item_id if side == 'item' else user_id
			removed_neighbor = user_id if side == 'item' else target_item_id
			for index, node_id in enumerate(node_ids):
				if node_id == endpoint_id:
					result[index] = self._drop_neighbor_signature(
						side, int(node_id), removed_neighbor, hop
					)
			return result

		# Update all affected rows together. This preserves the original second-
		# minimum rule while avoiding a Python/NumPy call for every neighbor.
		if side == 'item':
			endpoint, removed = target_item_id, user_id
			second, argmin = self._item_signature_second, self._item_signature_argmin
			neighbors = self.item_neighbors
			modified = self._drop_neighbor_signature('user', user_id, target_item_id, 1)
		else:
			endpoint, removed = user_id, target_item_id
			second, argmin = self._user_signature_second, self._user_signature_argmin
			neighbors = self.user_neighbors
			modified = self._drop_neighbor_signature('item', target_item_id, user_id, 1)
		affected = np.fromiter((removed in neighbors[int(n)] for n in node_ids), dtype=bool)
		without = np.where(argmin[hop][node_ids] == removed, second[hop][node_ids], result)
		other = affected & (node_ids != endpoint)
		result[other] = np.minimum(without[other], modified)
		result[node_ids == endpoint] = without[node_ids == endpoint]
		return result

	def _mean_group_similarity(
		self,
		target_signature,
		neighbor_signatures,
		neighbor_count,
	):
		if neighbor_count == 0:
			return np.zeros(self.max_way - 1, dtype=np.float32)

		features = np.zeros(self.max_way - 1, dtype=np.float32)
		matching = np.sum(neighbor_signatures == target_signature, axis=0)
		estimate = 1.0
		for selected in range(self.max_way - 1):
			denominator = neighbor_count - selected
			if denominator <= 0:
				break
			estimate = estimate * (matching - selected) / denominator
			features[selected] = np.clip(np.mean(estimate), 0.0, 1.0)
		return features

	def _pair_features(self, uid, iid, history, edge_context=None):
		active_sides = int(bool(self.include_item_side)) + int(bool(self.include_user_side))
		row = np.zeros(
			active_sides * self.max_hop * (self.max_way - 1),
			dtype=np.float32,
		)
		feature_index = 0

		def get_signatures(side, node_ids, hop):
			if edge_context is None:
				signatures = self.item_signatures if side == 'item' else self.user_signatures
				return signatures[hop][np.asarray(node_ids, dtype=np.int64)]
			return self._edge_excluded_signatures(
				side, node_ids, hop, edge_context
			)

		if self.include_item_side:
			for hop in range(1, self.max_hop + 1):
				target_signature = get_signatures('item', [iid], hop)[0]
				if history:
					neighbor_signatures = get_signatures('item', history, hop)
					item_features = self._mean_group_similarity(
						target_signature, neighbor_signatures, len(history)
					)
				else:
					item_features = np.zeros(self.max_way - 1, dtype=np.float32)
				row[feature_index:feature_index + self.max_way - 1] = item_features
				feature_index += self.max_way - 1

		if self.include_user_side:
			neighbors = set(self.item_neighbors[iid])
			if edge_context is not None and iid == edge_context['target_item_id']:
				neighbors.discard(uid)
			for hop in range(1, self.max_hop + 1):
				target_signature = get_signatures('user', [uid], hop)[0]
				if neighbors:
					neighbor_signatures = get_signatures('user', sorted(neighbors), hop)
					user_features = self._mean_group_similarity(
						target_signature, neighbor_signatures, len(neighbors)
					)
				else:
					user_features = np.zeros(self.max_way - 1, dtype=np.float32)
				row[feature_index:feature_index + self.max_way - 1] = user_features
				feature_index += self.max_way - 1

		return row

	def forward(self, feed_dict):
		self.check_list = []
		user_ids = feed_dict['user_id'].cpu().numpy()
		item_ids = feed_dict['item_id'].cpu().numpy()
		batch_size, candidate_count = item_ids.shape
		is_training = feed_dict['phase'] == 'train'
		target_item_ids = (
			feed_dict['target_item_id'].cpu().numpy() if is_training else None
		)
		active_sides = int(bool(self.include_item_side)) + int(bool(self.include_user_side))
		features = np.zeros(
			(batch_size, candidate_count, active_sides * self.max_hop * (self.max_way - 1)),
			dtype=np.float32,
		)

		for batch_index, uid in enumerate(user_ids):
			uid = int(uid)
			target_item_id = int(target_item_ids[batch_index]) if is_training else None
			history = set(self.train_clicked_set.get(uid, set()))
			if is_training:
				history.discard(target_item_id)
			history = sorted(history)
			edge_context = (
				self._edge_exclusion_context(uid, target_item_id) if is_training else None
			)

			for candidate_index, iid in enumerate(item_ids[batch_index]):
				iid = int(iid)
				if is_training and iid != target_item_id and not self.cache_training_negatives:
					features[batch_index, candidate_index] = self._pair_features(uid, iid, history, edge_context)
					continue
				cache_key = (
					('train', uid, target_item_id, iid) if is_training
					else ('eval', uid, iid)
				)
				if cache_key not in self._feature_cache:
					self._feature_cache[cache_key] = self._pair_features(
						uid, iid, history, edge_context
					)

				features[batch_index, candidate_index] = self._feature_cache[cache_key]

		feature_tensor = torch.from_numpy(features).to(self.device)
		user_emb = self.user_embeddings(feed_dict['user_id'])
		user_emb = user_emb[:, None, :].expand(-1, candidate_count, -1)
		predictor_input = torch.cat([feature_tensor, user_emb], dim=-1)
		prediction = self.mlp(predictor_input).view(batch_size, candidate_count)
		return {'prediction': prediction}
