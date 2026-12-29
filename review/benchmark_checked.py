"""A repeated, single-output, item-side one-hop complexity check."""
from pathlib import Path
import itertools
import json
import math
import statistics
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'analysis'),str(ROOT/'src')]
import tie_aware_eval as T
from complexity_benchmark import build_skeleton,exact_mean_group

def estimate(target,history,way):
    if len(history)<way-1:
        return 0.
    matches=(history==target).sum(axis=0)
    product=1.
    for r in range(way-1):
        product=product*(matches-r)/(len(history)-r)
    return float(np.clip(np.mean(product),0.,1.))

def timed(call,repeats=7):
    call()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter()
        call()
        values.append(time.perf_counter()-start)
    return statistics.median(values)

def main():
    corpus=T.load_corpus('Grocery_and_Gourmet_Food')
    sample=corpus.data_df['test'].sample(n=150,random_state=0)
    skeleton=build_skeleton(corpus,32,1)
    records=[]
    for row in sample.itertuples():
        history=sorted(corpus.train_clicked_set.get(int(row.user_id),set()))
        if len(history)>=2:
            records.append((int(row.item_id),history))
    exact={}
    costs=[]
    for way in (2,3):
        def exact_all():
            return np.asarray([exact_mean_group(skeleton.item_neighbors[i],[skeleton.item_neighbors[h] for h in history],way) for i,history in records])
        exact[way]=exact_all()
        duration=timed(exact_all)
        costs.append({'method':'exact','signature_size':None,'way':way,'us_per_pair':duration/len(records)*1e6,
                      'mean_combinations':float(np.mean([math.comb(len(h),way-1) for _,h in records]))})
    accuracy=[]
    for k in (32,64,128,256):
        model=build_skeleton(corpus,k,1)
        signatures=model._build_signatures()[0][1]
        for way in (2,3):
            def approximate_all():
                return np.asarray([estimate(signatures[i],signatures[h],way) for i,h in records])
            estimates=approximate_all()
            duration=timed(approximate_all)
            costs.append({'method':'MinHash','signature_size':k,'way':way,'us_per_pair':duration/len(records)*1e6})
            accuracy.append({'signature_size':k,'way':way,'mae':float(np.abs(estimates-exact[way]).mean()),
                             'correlation':float(np.corrcoef(estimates,exact[way])[0,1])})
    result={'dataset':'Grocery_and_Gourmet_Food','n_pairs':len(records),'hop':1,'side':'item',
            'sampling':'test rows, pandas sample random_state=0','repeats':7,'statistic':'median',
            'scope':'One requested way only; includes signature-array gathering; excludes signature precomputation.',
            'pair_cost':costs,'accuracy':accuracy}
    (ROOT/'review/benchmark_checked.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
