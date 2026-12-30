"""Full-catalog Recall/NDCG on a predeclared user cohort of course data.

This is not the paper's original dataset split. Users are fixed before scoring.
Train/dev positives are excluded, all test positives for each user are relevant.
Exact score ties are averaged uniformly rather than broken by item ID.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import scipy.sparse as sp
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
import tie_aware_eval as T
from fast_evaluation import evaluation_features
from full_catalog_features import FullCatalogFeatures

def ranking_metrics(scores,relevant,ks=(20,40)):
    if not len(scores) or not np.isfinite(scores).all() or not np.any(relevant):
        raise ValueError('Invalid full-catalog ranking input')
    values,inverse,counts=np.unique(scores,return_inverse=True,return_counts=True)
    positive=np.bincount(inverse,weights=np.asarray(relevant,dtype=float),minlength=len(values))[::-1]
    counts=counts[::-1]
    end=np.cumsum(counts)
    start=end-counts
    n_positive=int(np.sum(relevant))
    maximum=max(ks)
    discount=np.r_[0.,np.cumsum(1/np.log2(np.arange(1,maximum+1)+1))]
    result={}
    for k in ks:
        hits=float(np.sum(positive*np.clip((k-start)/counts,0,1)))
        dcg=float(np.sum((positive/counts)*(discount[np.minimum(end,k)]-discount[np.minimum(start,k)])))
        result[f'Recall@{k}']=hits/n_positive
        result[f'NDCG@{k}']=dcg/discount[min(k,n_positive)]
    return result

def cohort(corpus,dataset,all_users=False):
    folder=ROOT/'review/deadline'
    path=folder/f'cohort_{dataset}{"_all" if all_users else ""}.json'
    users=np.sort(corpus.data_df['test']['user_id'].unique())
    selected=users if dataset=='ML_1MTOPK' or all_users else np.sort(np.random.default_rng(20261230).choice(users,min(512,len(users)),replace=False))
    record={'dataset':dataset,'seed':20261230,'users':selected.tolist(),'total_test_users':len(users),
        'scope':'All test users' if dataset=='ML_1MTOPK' or all_users else 'Fixed 512-user uniform subset; not full test-user coverage',
        'mask':'Exclude train and dev positives; retain every test positive; exclude padding item zero'}
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        if previous['users']!=record['users']:
            raise ValueError('Frozen cohort mismatch')
    else:
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return selected,record

def interaction_matrix(corpus):
    rows=[]
    cols=[]
    for uid,items in corpus.train_clicked_set.items():
        rows.extend([uid]*len(items))
        cols.extend(items)
    return sp.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(corpus.n_users,corpus.n_items))

def exact_jaccard(corpus):
    history=interaction_matrix(corpus)
    intersection=(history.T@history).tocoo()
    degree=np.asarray(history.sum(axis=0)).ravel()
    intersection.data/=degree[intersection.row]+degree[intersection.col]-intersection.data
    return history,intersection.tocsr()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--model',choices=['checkpoint','POP','Jaccard'],default='checkpoint')
    p.add_argument('--tag',required=True)
    p.add_argument('--prepare_only',action='store_true')
    p.add_argument('--all_users',action='store_true')
    p.add_argument('--eval_seconds',type=int,default=0)
    args=p.parse_args()
    torch.set_num_threads(2)
    folder=ROOT/'review/deadline'
    folder.mkdir(exist_ok=True)
    corpus=T.load_corpus(args.dataset)
    if hasattr(corpus,'all_df'):
        del corpus.all_df
    users,protocol=cohort(corpus,args.dataset,args.all_users)
    if args.prepare_only:
        print('Frozen',args.dataset,'users=',len(users))
        return
    start=time.perf_counter()
    train=corpus.train_clicked_set
    dev={int(u):set(map(int,f.item_id)) for u,f in corpus.data_df['dev'].groupby('user_id')}
    test={int(u):set(map(int,f.item_id)) for u,f in corpus.data_df['test'].groupby('user_id')}
    catalogue=np.arange(1,corpus.n_items,dtype=np.int64)
    config={}
    checked=0
    if args.model=='checkpoint':
        model,cls,config=T.build_model(args.checkpoint,corpus)
        if config['model_name']=='BidirectionalJaccard':
            print('Build exact full-catalog signature indices',flush=True)
            indexed=FullCatalogFeatures(model)
        if config['model_name']=='LightGCN':
            with torch.no_grad():
                user_embeddings,item_embeddings=model.encoder(torch.arange(corpus.n_users),torch.arange(corpus.n_items)[:,None])
            # The encoder returns selected embeddings; all item vectors are flattened below.
            item_embeddings=item_embeddings.reshape(corpus.n_items,-1)
    elif args.model=='Jaccard':
        history,jaccard=exact_jaccard(corpus)
    else:
        history=interaction_matrix(corpus)
        popularity=np.asarray(history.sum(axis=0)).ravel()
    rows=[]
    for index,uid in enumerate(users):
        if args.eval_seconds and time.perf_counter()-start>args.eval_seconds:
            raise TimeoutError('Evaluation time budget reached; incomplete cohort not reported as complete.')
        uid=int(uid)
        excluded=train.get(uid,set()) | dev.get(uid,set())
        candidates=catalogue[~np.isin(catalogue,list(excluded))]
        relevant=np.isin(candidates,list(test[uid]))
        if args.model=='POP':
            scores=popularity[candidates]
        elif args.model=='Jaccard':
            scores=np.asarray((history.getrow(uid)@jaccard).toarray()).ravel()[candidates]/max(len(train.get(uid,set())),1)
        elif config['model_name']=='BPRMF':
            with torch.no_grad():
                scores=(model.u_embeddings.weight[uid]*model.i_embeddings.weight[candidates]).sum(dim=-1).numpy()
        elif config['model_name']=='LightGCN':
            with torch.no_grad():
                scores=(user_embeddings[uid]*item_embeddings[candidates]).sum(dim=-1).numpy()
        else:
            outputs=[]
            all_features=indexed.features(uid,candidates)
            for first in range(0,len(candidates),256):
                items=candidates[first:first+256]
                features=all_features[first:first+256]
                if index==0 and first==0:
                    np.testing.assert_array_equal(features[:100],evaluation_features(model,uid,items[:100]))
                    scalar=np.stack([model._pair_features(uid,int(i),sorted(train.get(uid,set()))) for i in items[:10]])
                    np.testing.assert_array_equal(features[:10],scalar)
                    checked+=10
                with torch.no_grad():
                    ft=torch.from_numpy(features)
                    emb=model.user_embeddings.weight[uid].expand(len(items),-1)
                    outputs.append(model.mlp(torch.cat([ft,emb],dim=-1)).ravel().numpy())
            scores=np.concatenate(outputs)
        metrics=ranking_metrics(scores,relevant)
        rows.append({'user_id':uid,'candidates':len(candidates),'positives':int(relevant.sum()),**metrics})
        if (index+1)%32==0:
            print(args.tag,index+1,'/',len(users),'seconds',round(time.perf_counter()-start,1),flush=True)
    summary={key:float(np.mean([r[key] for r in rows])) for key in ['Recall@20','Recall@40','NDCG@20','NDCG@40']}
    result={'tag':args.tag,'protocol':protocol,'model':args.model,'config':config,'n_users':len(users),
        'seconds':time.perf_counter()-start,'candidate_mean':float(np.mean([r['candidates'] for r in rows])),
        'scalar_features_checked':checked,'summary':summary,'per_user':rows,
        'computation':'exact inverted signature groups' if args.model=='checkpoint' and config['model_name']=='BidirectionalJaccard' else 'baseline direct scoring'}
    if args.checkpoint:
        result['checkpoint_sha256']=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        if config['model_name']=='BidirectionalJaccard':
            result['count_cache']={'hits':indexed.cache_hits,'misses':indexed.cache_misses,'bytes':indexed.cache_bytes,'limit_bytes':indexed.cache_limit}
    (folder/f'full_{args.dataset}_{args.tag}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(args.tag,summary,'seconds=',result['seconds'],flush=True)

if __name__=='__main__':
    main()
