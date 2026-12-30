"""Exact signature match counts via inverted hash groups and sparse incidence.

Only the computation order changes. No neighborhoods, edge sets, signature
values, or aggregation definitions are approximated beyond the model itself.
"""
import numpy as np
import scipy.sparse as sp
from collections import OrderedDict
from fast_evaluation import _aggregate

class FullCatalogFeatures:
    def __init__(self,model):
        self.model=model
        rows=[]
        cols=[]
        for uid,items in model.train_clicked_set.items():
            rows.extend([uid]*len(items))
            cols.extend(items)
        self.incidence=sp.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(model.user_num,model.item_num))
        self.degree=np.asarray(self.incidence.sum(axis=0)).ravel().astype(np.int64)
        self.item_codes={}
        self.item_bins={}
        self.user_codes={}
        self.user_groups={}
        self.count_cache=OrderedDict()
        self.cache_bytes=0
        self.cache_limit=(256 if model.item_num>20000 else 96)*1024*1024
        self.cache_hits=0
        self.cache_misses=0
        for hop in range(1,model.max_hop+1):
            if model.include_item_side:
                signature=model.item_signatures[hop]
                self.item_codes[hop]=np.column_stack([np.unique(signature[:,k],return_inverse=True)[1] for k in range(model.signature_size)]).astype(np.int32)
                self.item_bins[hop]=self.item_codes[hop].max(axis=0)+1
            if model.include_user_side:
                signature=model.user_signatures[hop]
                codes=np.column_stack([np.unique(signature[:,k],return_inverse=True)[1] for k in range(model.signature_size)]).astype(np.int32)
                self.user_codes[hop]=codes
                groups=[]
                for k in range(model.signature_size):
                    order=np.argsort(codes[:,k],kind='stable').astype(np.int32)
                    starts=np.r_[0,np.cumsum(np.bincount(codes[:,k]))]
                    groups.append((order,starts))
                self.user_groups[hop]=groups

    def features(self,uid,items):
        model=self.model
        uid=int(uid)
        items=np.asarray(items,dtype=np.int64)
        history=np.asarray(sorted(model.train_clicked_set.get(uid,set())),dtype=np.int64)
        sorted_unique=bool(np.all(items[1:]>items[:-1]))
        blocks=[]
        if model.include_item_side:
            for hop in range(1,model.max_hop+1):
                codes=self.item_codes[hop]
                matching=np.zeros((len(items),model.signature_size),dtype=np.int32)
                for k in range(model.signature_size):
                    frequencies=np.bincount(codes[history,k],minlength=int(self.item_bins[hop][k]))
                    matching[:,k]=frequencies[codes[items,k]]
                blocks.append(_aggregate(matching,np.full(len(items),len(history)),model.max_way))
        if model.include_user_side:
            for hop in range(1,model.max_hop+1):
                matching=np.zeros((len(items),model.signature_size),dtype=np.int32)
                for k,(order,starts) in enumerate(self.user_groups[hop]):
                    code=self.user_codes[hop][uid,k]
                    key=(hop,k,int(code))
                    cached=self.count_cache.get(key)
                    if cached is None:
                        self.cache_misses+=1
                        neighbors=order[starts[code]:starts[code+1]]
                        count=np.asarray(self.incidence[neighbors].sum(axis=0)).ravel().astype(np.int32)
                        indices=np.flatnonzero(count).astype(np.int32)
                        if 2*len(indices)<len(count):
                            cached=(indices,count[indices])
                        else:
                            cached=(None,count)
                        nbytes=sum(x.nbytes for x in cached if x is not None)
                        while self.count_cache and self.cache_bytes+nbytes>self.cache_limit:
                            _,old=self.count_cache.popitem(last=False)
                            self.cache_bytes-=sum(x.nbytes for x in old if x is not None)
                        if nbytes<=self.cache_limit:
                            self.count_cache[key]=cached
                            self.cache_bytes+=nbytes
                    else:
                        self.cache_hits+=1
                        self.count_cache.move_to_end(key)
                    indices,counts=cached
                    if indices is None:
                        matching[:,k]=counts[items]
                    elif sorted_unique:
                        positions=np.searchsorted(items,indices)
                        valid=positions<len(items)
                        valid[valid]=items[positions[valid]]==indices[valid]
                        matching[positions[valid],k]=counts[valid]
                    elif len(indices):
                        positions=np.searchsorted(indices,items)
                        valid=positions<len(indices)
                        valid[valid]=indices[positions[valid]]==items[valid]
                        matching[valid,k]=counts[positions[valid]]
                blocks.append(_aggregate(matching,self.degree[items],model.max_way))
        return np.concatenate(blocks,axis=1) if blocks else np.empty((len(items),0),dtype=np.float32)
