# -*- coding: UTF-8 -*-
"""Complexity and estimator-accuracy benchmark (no training required).

Three measurements on the Amazon Grocery_and_Gourmet_Food graph:
  1. MinHash signature construction time vs signature size K and max hops.
  2. Per-(user, item) feature time: MinHash estimator vs exact enumeration of
     all C(|history|, p-1) p-way subsets.
  3. Estimator accuracy: |MinHash estimate - exact mean p-way Jaccard| vs K.

Usage:
    python analysis/complexity_benchmark.py [--pairs 300]
"""
import argparse
import io
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from models.general.BidirectionalJaccard import BidirectionalJaccard  # noqa: E402

DATASET = 'Grocery_and_Gourmet_Food'


def load_corpus():
    path = os.path.join(ROOT, 'data', DATASET, 'BaseReader.pkl')
    with open(path, 'rb') as handle:
        return pickle.load(handle)


def build_skeleton(corpus, signature_size, max_hop, max_way=3):
    """Create a BidirectionalJaccard instance without running the full __init__."""
    model = BidirectionalJaccard.__new__(BidirectionalJaccard)
    model.signature_size = signature_size
    model.max_hop = max_hop
    model.max_way = max_way
    model.user_num = corpus.n_users
    model.item_num = corpus.n_items
    model.train_clicked_set = corpus.train_clicked_set
    model.user_neighbors = [set(corpus.train_clicked_set.get(u, set()))
                            for u in range(corpus.n_users)]
    model.item_neighbors = [set() for _ in range(corpus.n_items)]
    for uid, items in enumerate(model.user_neighbors):
        for iid in items:
            model.item_neighbors[iid].add(uid)
    model._hash_prime = 2147483647
    model._base_universe = max(corpus.n_users, corpus.n_items)
    rng = np.random.default_rng(2026)
    model._hash_coefficients = rng.integers(
        1, model._hash_prime, size=(2, signature_size), dtype=np.int64)
    model._item_signature_second = None
    model._user_signature_second = None
    model._item_signature_argmin = None
    model._user_signature_argmin = None
    model.item_signatures = None
    model.user_signatures = None
    return model


def measure_signature_build(corpus, sizes, hops):
    rows = []
    for max_hop in hops:
        for size in sizes:
            model = build_skeleton(corpus, size, max_hop)
            start = time.perf_counter()
            (model.item_signatures, model.user_signatures,
             model._item_signature_second, model._user_signature_second,
             model._item_signature_argmin, model._user_signature_argmin) = \
                model._build_signatures()
            elapsed = time.perf_counter() - start
            rows.append({'signature_size': size, 'max_hop': max_hop,
                         'seconds': elapsed})
            print('build  K=%-4d hop=%d  %.2f s' % (size, max_hop, elapsed))
            del model
    return rows


def item_neighborhoods(model, max_hop):
    """Exact neighborhood sets on the item side for every item."""
    sets = {1: [set(s) for s in model.item_neighbors]}
    for hop in range(2, max_hop + 1):
        prev = sets[hop - 1]
        current = []
        for item, users in enumerate(model.item_neighbors):
            union = set()
            for user in users:
                for other in model.user_neighbors[user]:
                    union |= sets[hop - 1][other] if hop - 1 > 1 else set()
            current.append(union)
        sets[hop] = current
    return sets


def exact_item_neighborhoods(model, max_hop):
    """Union of the opposite-side neighborhoods: N_i^(l) for item i."""
    hop1 = [set(s) for s in model.item_neighbors]
    sets = {1: hop1}
    for hop in range(2, max_hop + 1):
        result = []
        for item, users in enumerate(model.item_neighbors):
            union = set()
            for user in users:
                union |= model.user_neighbors[user]
            result.append(union)
        sets[hop] = result
    return sets


def exact_mean_group(target_set, history_sets, way):
    combos = list(itertools.combinations(range(len(history_sets)), way - 1))
    if not combos:
        return 0.0
    total = 0.0
    for combo in combos:
        inter = set(target_set)
        union = set(target_set)
        for index in combo:
            inter &= history_sets[index]
            union |= history_sets[index]
        total += (len(inter) / len(union)) if union else 0.0
    return total / len(combos)


def sample_pairs(corpus, count, seed=0):
    df = pd.read_csv(os.path.join(ROOT, 'data', DATASET, 'test.csv'), sep='\t')
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(count, len(df)), replace=False)
    pairs = []
    for row in df.iloc[idx].itertuples():
        history = sorted(corpus.train_clicked_set.get(int(row.user_id), set()))
        if len(history) >= 2:
            pairs.append((int(row.user_id), int(row.item_id), history))
    return pairs


def measure_pair_cost(model, neighbor_sets, pairs, sizes):
    """Time the MinHash estimator and the exact enumeration on the same pairs."""
    results = {'exact': {}, 'minhash': {}}
    item_sets_h1 = neighbor_sets[1]

    for way in (2, 3):
        start = time.perf_counter()
        total = 0.0
        combinations = 0
        for uid, iid, history in pairs:
            target = item_sets_h1[iid]
            hist_sets = [item_sets_h1[h] for h in history]
            total += exact_mean_group(target, hist_sets, way)
            combinations += len(list(itertools.combinations(range(len(history)), way - 1)))
        elapsed = time.perf_counter() - start
        results['exact'][str(way)] = {
            'seconds': elapsed,
            'microseconds_per_pair': elapsed / len(pairs) * 1e6,
            'mean_combinations': combinations / len(pairs),
            'mean_feature': total / len(pairs),
        }
        print('exact   way=%d  %.1f us/pair  C(|H|,p-1) avg=%.1f' % (
            way, results['exact'][str(way)]['microseconds_per_pair'],
            results['exact'][str(way)]['mean_combinations']))

    for size in sizes:
        sub = build_skeleton(model.corpus, size, 1, max_way=3)
        (sub.item_signatures, sub.user_signatures,
         sub._item_signature_second, sub._user_signature_second,
         sub._item_signature_argmin, sub._user_signature_argmin) = sub._build_signatures()
        sub.corpus = model.corpus
        for way in (2, 3):
            start = time.perf_counter()
            for uid, iid, history in pairs:
                target_signature = sub.item_signatures[1][iid]
                neighbor_signatures = sub.item_signatures[1][np.asarray(history, dtype=np.int64)]
                sub._mean_group_similarity(target_signature, neighbor_signatures, len(history))
            elapsed = time.perf_counter() - start
            results['minhash'].setdefault(str(size), {})[str(way)] = {
                'seconds': elapsed,
                'microseconds_per_pair': elapsed / len(pairs) * 1e6,
            }
            print('minhash K=%-4d way=%d  %.1f us/pair' % (
                size, way, elapsed / len(pairs) * 1e6))
        del sub
    return results


def measure_accuracy(corpus, pairs, sizes):
    """|MinHash estimate - exact mean| for way=2 and way=3, item side, hop 1."""
    neighbor_sets = exact_item_neighborhoods(build_skeleton(corpus, 32, 1), 1)
    item_sets = neighbor_sets[1]
    exact = {2: [], 3: []}
    for uid, iid, history in pairs:
        target = item_sets[iid]
        hist_sets = [item_sets[h] for h in history]
        for way in (2, 3):
            exact[way].append(exact_mean_group(target, hist_sets, way))
    exact = {k: np.asarray(v) for k, v in exact.items()}

    report = []
    for size in sizes:
        model = build_skeleton(corpus, size, 1, max_way=3)
        (model.item_signatures, model.user_signatures,
         model._item_signature_second, model._user_signature_second,
         model._item_signature_argmin, model._user_signature_argmin) = \
            model._build_signatures()
        for way in (2, 3):
            estimates = []
            for uid, iid, history in pairs:
                feats = model._mean_group_similarity(
                    model.item_signatures[1][iid],
                    model.item_signatures[1][np.asarray(history, dtype=np.int64)],
                    len(history))
                estimates.append(float(feats[way - 2]))
            estimates = np.asarray(estimates)
            error = np.abs(estimates - exact[way])
            report.append({
                'signature_size': size, 'way': way,
                'mean_abs_error': float(error.mean()),
                'p95_abs_error': float(np.percentile(error, 95)),
                'corr_with_exact': float(np.corrcoef(estimates, exact[way])[0, 1]),
            })
            print('accuracy K=%-4d way=%d  MAE=%.4f  p95=%.4f  corr=%.3f' % (
                size, way, error.mean(), np.percentile(error, 95),
                np.corrcoef(estimates, exact[way])[0, 1]))
        del model
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', type=int, default=300)
    parser.add_argument('--sizes', type=int, nargs='+', default=[32, 64, 128, 256])
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    corpus = load_corpus()
    print('graph: users=%d items=%d train_edges=%d' % (
        corpus.n_users - 1, corpus.n_items - 1,
        sum(len(s) for s in corpus.train_clicked_set.values())))

    build_rows = measure_signature_build(corpus, args.sizes, [1, 2])
    pairs = sample_pairs(corpus, args.pairs)
    print('sampled %d (user,item) test pairs, avg history %.1f' % (
        len(pairs), np.mean([len(p[2]) for p in pairs])))

    holder = type('Holder', (), {})()
    holder.corpus = corpus
    minhash_rows = measure_pair_cost(holder, exact_item_neighborhoods(
        build_skeleton(corpus, 32, 1), 1), pairs, args.sizes)
    accuracy_rows = measure_accuracy(corpus, pairs, args.sizes)

    payload = {
        'dataset': DATASET,
        'n_pairs': len(pairs),
        'signature_build': build_rows,
        'pair_cost': minhash_rows,
        'accuracy': accuracy_rows,
    }
    suffix = ('_' + args.tag) if args.tag else ''
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'complexity_benchmark%s.json' % suffix)
    with io.open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print('saved -> %s' % out_path)


if __name__ == '__main__':
    main()
