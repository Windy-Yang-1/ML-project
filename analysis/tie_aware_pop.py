# -*- coding: UTF-8 -*-
"""Tie-aware metrics of the popularity baseline.

POP has no trainable parameters and therefore no checkpoint; its score is the
training popularity count, so candidates with equal counts are exact ties.

Usage:
    python analysis/tie_aware_pop.py
"""
import importlib
import io
import json
import os
import pickle
import sys
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))

import tie_aware_eval as T  # noqa: E402

DATASETS = ['Grocery_and_Gourmet_Food', 'ML_1MTOPK']


def main():
    results = {}
    for dataset in DATASETS:
        corpus = T.load_corpus(dataset)
        module = importlib.import_module('models.general.POP')
        model_class = module.POP
        args = SimpleNamespace(device=torch.device('cpu'), model_path='', buffer=1,
                               num_neg=1, dropout=0.0, test_all=0)
        model = model_class(args, corpus)
        predictions = T.predictions_for(model, model_class, corpus, 'test', 512)
        metrics = T.tie_metrics(predictions)
        results[dataset] = metrics
        print('%-24s mean_tie=%.1f frac_ties=%.3f HR@5 pess=%.4f exp=%.4f opt=%.4f NDCG@5 exp=%.4f' % (
            dataset, metrics['mean_tie_group'], metrics['frac_with_ties'],
            metrics['HR@5']['pessimistic'], metrics['HR@5']['expected'],
            metrics['HR@5']['optimistic'], metrics['NDCG@5']['expected']))

    out = os.path.join(ROOT, 'analysis', 'tie_aware_pop.json')
    with io.open(out, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print('saved -> %s' % out)


if __name__ == '__main__':
    main()
