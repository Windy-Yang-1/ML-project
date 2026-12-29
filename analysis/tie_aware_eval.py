# -*- coding: UTF-8 -*-
"""Tie-aware re-evaluation of a saved BidirectionalJaccard checkpoint.

BaseRunner.evaluate_method computes
    gt_rank = (predictions >= predictions[:, 0]).sum()
i.e. candidates tied with the ground-truth item are all counted *ahead* of it
(pessimistic).  Models whose features are few integer/coarse similarity values
produce many exact ties, so this convention penalises them heavily and makes
the reported numbers incomparable across configurations.

This script re-scores a checkpoint and reports three conventions:
    pessimistic : as BaseRunner (should reproduce the reported metrics)
    expected    : ties broken uniformly at random (expected HR@k / NDCG@k)
    optimistic  : tie group placed behind the ground truth (as in the rec files)

Usage:
    python analysis/tie_aware_eval.py --checkpoint model/BidirectionalJaccard/XXX.pt
"""
import argparse
import importlib
import io
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

general_models = importlib.import_module('models.general')  # noqa: E402


def parse_checkpoint(path):
    """Return (model_name, dataset, seed, extra_args) from a checkpoint name."""
    sidecar = str(path) + '.json'
    if os.path.exists(sidecar):
        with open(sidecar, encoding='utf-8') as handle:
            config = json.load(handle).get('config')
        extras = {k:v for k,v in config.items() if k not in ('model_name','dataset','random_seed')}
        return config['model_name'], config['dataset'], str(config['random_seed']), extras
    tokens = os.path.basename(path)[:-3].split('__')
    extras = {}
    for token in tokens[3:]:
        if '=' in token:
            key, value = token.split('=', 1)
            try:
                extras[key] = int(value)
            except ValueError:
                extras[key] = float(value)
    return tokens[0], tokens[1], tokens[2], extras


def build_model(checkpoint, corpus, device='cpu'):
    model_name, dataset, seed, extras = parse_checkpoint(checkpoint)
    args = SimpleNamespace(
        device=torch.device(device), model_path=checkpoint, buffer=1,
        num_neg=1, dropout=0.0, test_all=0, **extras)
    if model_name == 'BidirectionalJaccard':
        args.mlp_hidden = extras.get('mlp_hidden', [64, 32])
    module = importlib.import_module('models.general.' + model_name)
    model_class = getattr(module, model_name)
    model = model_class(args, corpus).to(args.device)
    checkpoint_path = os.path.abspath(checkpoint)
    if os.name == 'nt' and not checkpoint_path.startswith('\\\\?\\'):
        checkpoint_path = '\\\\?\\' + checkpoint_path
    with open(checkpoint_path, 'rb') as handle:
        state = torch.load(handle, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    cfg = {'model_name': model_name, 'dataset': dataset, 'random_seed': seed}
    cfg.update(extras)
    return model, model_class, cfg


def load_corpus(dataset, data_path=None):
    """Rebuild missing reader caches from the supplied CSVs."""
    from helpers.BaseReader import BaseReader
    prefix = os.path.abspath(data_path or os.path.join(ROOT, 'data'))
    corpus_path = os.path.join(prefix, dataset, 'BaseReader.pkl')
    if os.path.exists(corpus_path):
        with open(corpus_path, 'rb') as handle:
            return pickle.load(handle)
    corpus = BaseReader(SimpleNamespace(path=prefix, dataset=dataset, sep='\t'))
    with open(corpus_path, 'wb') as handle:
        pickle.dump(corpus, handle)
    return corpus


def predictions_for(model, model_class, corpus, phase='test', batch_size=64):
    dataset = model_class.Dataset(model, corpus, phase)
    dataset.prepare()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=dataset.collate_batch)
    outputs = []
    for batch in loader:
        batch = {k: (v.to(model.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            outputs.append(model(batch)['prediction'].cpu().numpy())
    return np.concatenate(outputs, axis=0)


def tie_metrics(predictions, ks=(5, 10, 20, 50)):
    positive = predictions[:, 0]
    others = predictions[:, 1:]
    greater = (others > positive[:, None]).sum(axis=1)
    ties = (others == positive[:, None]).sum(axis=1)  # excludes the positive
    optimistic_rank = greater + 1                     # positive first in its tie group
    pessimistic_rank = greater + ties + 1             # positive last in its tie group
    tie_size = pessimistic_rank - optimistic_rank + 1

    out = {
        'n_instances': int(len(positive)),
        'mean_tie_group': float(tie_size.mean()),
        'frac_with_ties': float((ties > 0).mean()),
        'max_tie_group': int(tie_size.max()),
        'frac_opt_rank_le5': float((optimistic_rank <= 5).mean()),
    }
    max_rank = int(pessimistic_rank.max())
    ranks = np.arange(1, max_rank + 1)
    for k in ks:
        gain = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
        cum_gain = np.concatenate([[0.0], np.cumsum(gain)])
        expected_ndcg = (cum_gain[pessimistic_rank] - cum_gain[optimistic_rank - 1]) / tie_size
        out['HR@%d' % k] = {
            'pessimistic': float((pessimistic_rank <= k).mean()),
            'expected': float(np.clip((k - optimistic_rank + 1) / tie_size, 0.0, 1.0).mean()),
            'optimistic': float((optimistic_rank <= k).mean()),
        }
        out['NDCG@%d' % k] = {
            'pessimistic': float((np.where(pessimistic_rank <= k,
                                           1.0 / np.log2(pessimistic_rank + 1.0), 0.0)).mean()),
            'expected': float(expected_ndcg.mean()),
            'optimistic': float((np.where(optimistic_rank <= k,
                                          1.0 / np.log2(optimistic_rank + 1.0), 0.0)).mean()),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--phase', type=str, default='test')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--data_path', default=None)
    parser.add_argument('--output_dir', default=os.path.join(ROOT, 'analysis'))
    args = parser.parse_args()

    model_name, dataset, seed, extras = parse_checkpoint(args.checkpoint)
    corpus = load_corpus(dataset, args.data_path)

    model, model_class, cfg = build_model(args.checkpoint, corpus)
    predictions = predictions_for(model, model_class, corpus, args.phase, args.batch_size)
    os.makedirs(args.output_dir, exist_ok=True)
    np.save(os.path.join(args.output_dir, 'preds_%s.npy' % (args.tag or 'run')), predictions)
    metrics = tie_metrics(predictions)
    metrics['config'] = cfg
    metrics['checkpoint'] = os.path.basename(args.checkpoint)
    metrics['phase'] = args.phase

    print('%-22s mean_tie_group=%.1f frac_ties=%.3f HR@5 pess=%.4f exp=%.4f opt=%.4f' % (
        args.tag or model_name, metrics['mean_tie_group'], metrics['frac_with_ties'],
        metrics['HR@5']['pessimistic'], metrics['HR@5']['expected'], metrics['HR@5']['optimistic']))
    metrics['candidate_count'] = int(predictions.shape[1])
    out = os.path.join(args.output_dir,
                       'tie_aware_%s_%s.json' % (dataset, (args.tag or model_name)))
    with io.open(out, 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    print('saved -> %s' % out)


if __name__ == '__main__':
    main()
