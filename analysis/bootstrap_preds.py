# -*- coding: UTF-8 -*-
"""Paired bootstrap of per-instance ranking metrics computed from saved predictions.

Uses analysis/preds_<tag>.npy written by analysis/tie_aware_eval.py
(shape = n_instances x n_candidates, column 0 = ground-truth item).
Because every model is scored on the same candidate set row by row, the
bootstrap is paired on instances.

Both tie conventions are reported:
    pessimistic : (pred >= pred_pos).sum()   -- as BaseRunner.evaluate_method
    expected    : ties broken uniformly at random

Usage:
    python analysis/bootstrap_preds.py
"""
import glob
import io
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 5000
SEED = 7
N_INSTANCES = {'Grocery_and_Gourmet_Food': 14681, 'ML_1MTOPK': 2877}


def per_instance(predictions, k=5):
    positive = predictions[:, 0]
    others = predictions[:, 1:]
    greater = (others > positive[:, None]).sum(axis=1)
    ties = (others == positive[:, None]).sum(axis=1)
    opt = greater + 1
    pess = greater + ties + 1
    size = pess - opt + 1
    hr_pess = (pess <= k).astype(np.float64)
    ndcg_pess = np.where(pess <= k, 1.0 / np.log2(pess + 1.0), 0.0)
    hr_exp = np.clip((k - opt + 1) / size, 0.0, 1.0)
    ranks = np.arange(1, int(pess.max()) + 1)
    gain = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    cum = np.concatenate([[0.0], np.cumsum(gain)])
    ndcg_exp = (cum[pess] - cum[opt - 1]) / size
    return {'HR@5_pess': hr_pess, 'NDCG@5_pess': ndcg_pess,
            'HR@5_exp': hr_exp, 'NDCG@5_exp': ndcg_exp}


def main():
    files = sorted(glob.glob(os.path.join(ROOT, 'analysis', 'preds_*.npy')))
    if not files:
        raise FileNotFoundError('No prediction arrays found. Historical bootstrap JSON was left unchanged; use review/cluster_bootstrap.py for the new checked results.')
    by_dataset = {}
    for path in files:
        tag = os.path.basename(path)[len('preds_'):-len('.npy')]
        preds = np.load(path)
        dataset = next((d for d, n in N_INSTANCES.items() if n == len(preds)), None)
        if dataset is None:
            print('skip %s (%d rows)' % (tag, len(preds)))
            continue
        by_dataset.setdefault(dataset, {})[tag] = per_instance(preds)

    results = {}
    for dataset, models in by_dataset.items():
        rng = np.random.default_rng(SEED)
        n = N_INSTANCES[dataset]
        idx = rng.integers(0, n, size=(N_BOOT, n))
        primary = 'bprmf_amazon' if dataset == 'Grocery_and_Gourmet_Food' else 'bprmf_ml1m'
        naive = 'hop1' if dataset == 'Grocery_and_Gourmet_Food' else 'hop1_ml1m'
        graph = 'lightgcn_amazon' if dataset == 'Grocery_and_Gourmet_Food' else 'lightgcn_ml1m'
        ref_names = [r for r in (primary, naive, graph) if r in models]
        print('\n=== %s ===' % dataset)
        print('%-22s %8s %8s %8s %8s' % ('tag', 'HR@5p', 'NDCG@5p', 'HR@5e', 'NDCG@5e'))
        entry = {}
        for tag, m in models.items():
            row = {k: float(v.mean()) for k, v in m.items()}
            row['vs'] = {}
            for ref_name in ref_names:
                if tag == ref_name:
                    continue
                ref = models[ref_name]
                comp = {}
                for key in ('HR@5_pess', 'NDCG@5_pess', 'HR@5_exp', 'NDCG@5_exp'):
                    delta = m[key] - ref[key]
                    boot = delta[idx].mean(axis=1)
                    comp['d_' + key] = float(delta.mean())
                    comp['ci_' + key] = [float(np.percentile(boot, 2.5)),
                                         float(np.percentile(boot, 97.5))]
                row['vs'][ref_name] = comp
                if ref_name == primary:
                    row['d_HR@5_exp'] = comp['d_HR@5_exp']  # kept for build_tables.py
                    row['ci_HR@5_exp'] = comp['ci_HR@5_exp']
                    row['d_NDCG@5_exp'] = comp['d_NDCG@5_exp']
                    row['ci_NDCG@5_exp'] = comp['ci_NDCG@5_exp']
            entry[tag] = row
            line = '%-22s %8.4f %8.4f %8.4f %8.4f' % (
                tag, row['HR@5_pess'], row['NDCG@5_pess'], row['HR@5_exp'], row['NDCG@5_exp'])
            if ref_names and tag != primary and primary in row['vs']:
                comp = row['vs'][primary]
                line += '   vs %s: dHR5=%+.4f [%+.4f,%+.4f]  dNDCG5=%+.4f [%+.4f,%+.4f]' % (
                    primary, comp['d_HR@5_exp'], *comp['ci_HR@5_exp'],
                    comp['d_NDCG@5_exp'], *comp['ci_NDCG@5_exp'])
            print(line)
        if naive in models:
            print('--- 同族基线对比（vs %s，期望口径） ---' % naive)
            ref = models[naive]
            for tag, m in models.items():
                if tag == naive:
                    continue
                comp = entry[tag]['vs'][naive]
                print('%-22s dHR5=%+.4f [%+.4f,%+.4f]  dNDCG5=%+.4f [%+.4f,%+.4f]' % (
                    tag, comp['d_HR@5_exp'], *comp['ci_HR@5_exp'],
                    comp['d_NDCG@5_exp'], *comp['ci_NDCG@5_exp']))
        results[dataset] = entry

    out = os.path.join(ROOT, 'analysis', 'bootstrap_preds.json')
    with io.open(out, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print('\nsaved -> %s' % out)


if __name__ == '__main__':
    main()
