"""Batch the existing evaluation feature calculation; no training-edge changes.

The match counts and floating point estimator are identical to _pair_features.
Each candidate retains its own neighborhood and original candidate position.
"""
import numpy as np
import torch


def _aggregate(matching, degree, max_way):
    degree = np.broadcast_to(np.asarray(degree), (len(matching),))
    result = np.zeros((len(matching), max_way-1), dtype=np.float32)
    for way in range(2, max_way+1):
        valid = degree >= way-1
        estimate = np.ones((int(valid.sum()), matching.shape[1]), dtype=np.float64)
        for selected in range(way-1):
            estimate = estimate * (matching[valid]-selected) / (degree[valid,None]-selected)
        result[valid,way-2] = np.clip(estimate.mean(axis=1),0,1)
    return result


def evaluation_features(model, uid, items):
    """Feature matrix for one user's candidate list on the full training graph."""
    items=np.asarray(items,dtype=np.int64)
    history=np.asarray(sorted(model.train_clicked_set.get(int(uid),set())),dtype=np.int64)
    blocks=[]
    if model.include_item_side:
        for hop in range(1,model.max_hop+1):
            signature=model.item_signatures[hop]
            matches=(signature[items,None,:] == signature[history][None,:,:]).sum(axis=1)
            blocks.append(_aggregate(matches,np.full(len(items),len(history)),model.max_way))
    if model.include_user_side:
        neighbors=[np.asarray(sorted(model.item_neighbors[int(i)]),dtype=np.int64) for i in items]
        degree=np.asarray([len(n) for n in neighbors])
        valid=degree>0
        starts=np.r_[0,np.cumsum(degree)]
        flattened=np.concatenate(neighbors)
        for hop in range(1,model.max_hop+1):
            matches=np.zeros((len(items),model.signature_size),dtype=np.int64)
            if len(flattened):
                equal=model.user_signatures[hop][flattened] == model.user_signatures[hop][int(uid)]
                matches[valid]=np.add.reduceat(equal,starts[:-1][valid],axis=0)
            blocks.append(_aggregate(matches,degree,model.max_way))
    return np.concatenate(blocks,axis=1) if blocks else np.empty((len(items),0),dtype=np.float32)


def predictions_for(model, corpus, phase='test', batch_size=64, verify_rows=3):
    """Score without a Python call and feature-cache entry for every candidate."""
    frame=corpus.data_df[phase]
    predictions=[]
    features=[]
    users=[]
    checked=0
    for row_idx,row in enumerate(frame.itertuples()):
        uid=int(row.user_id)
        items=np.asarray([int(row.item_id),*row.neg_items],dtype=np.int64)
        f=evaluation_features(model,uid,items)
        if row_idx<verify_rows:
            history=sorted(model.train_clicked_set.get(uid,set()))
            expected=np.stack([model._pair_features(uid,int(i),history) for i in items])
            np.testing.assert_array_equal(f,expected)
            checked+=len(items)
        features.append(f)
        users.append(uid)
        if len(users)==batch_size or row_idx==len(frame)-1:
            ft=torch.from_numpy(np.stack(features)).to(model.device)
            with torch.no_grad():
                emb=model.user_embeddings(torch.tensor(users,device=model.device))
                emb=emb[:,None,:].expand(-1,ft.shape[1],-1)
                scores=model.mlp(torch.cat([ft,emb],dim=-1)).squeeze(-1)
                predictions.append(scores.cpu().numpy())
            features=[]
            users=[]
        if (row_idx+1)%2000==0:
            print(f'  scored {row_idx+1}/{len(frame)}',flush=True)
    return np.concatenate(predictions),checked
