"""Lazy old-data replay and deterministic batches with an exact old/new ratio."""
from __future__ import annotations
import torch
from torch.utils.data import Dataset,Sampler
from Dataset.dataset import PathJSONLDataset, encode_sample
import json


class ReplayDataset(Dataset):
    """Old JSONL already has all valid GT; do not cache the full training pool."""
    def __init__(self,path,independent_transition_guides=False):
        self.dataset=PathJSONLDataset(path,max_lines=32,max_points=32)
        self.independent_transition_guides=independent_transition_guides
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        if self.independent_transition_guides:
            from Dataset.transition_guide import rebuild_transition_guide
            with self.dataset.path.open("rb") as f:
                f.seek(self.dataset.offsets[index])
                row=json.loads(f.readline())
            item=encode_sample(rebuild_transition_guide(row),32,32)
        else:
            item=self.dataset[index]
        item['gt_valid_mask']=torch.ones(81,dtype=torch.bool)
        return item


class MixedReplayBatchSampler(Sampler):
    """Indices address ConcatDataset([old_pool,new_pool]). Resume by set_epoch.

    Each pool is sampled without replacement until its own permutation runs out.
    Re-shuffle on exhaustion; epoch sampling is independent of previous iterators.
    """
    def __init__(self,old_count,new_count,old_per_batch=14,new_per_batch=2,steps=30,seed=42):
        values=(old_count,new_count,old_per_batch,new_per_batch,steps,seed)
        if any(isinstance(v,bool) or not isinstance(v,int) for v in values):raise ValueError('Sampler values must be integers')
        if min(values[:-1])<1 or old_count<old_per_batch or new_count<new_per_batch:raise ValueError('Insufficient replay pools or invalid batch/step size')
        self.old_count=old_count;self.new_count=new_count;self.old_per_batch=old_per_batch;self.new_per_batch=new_per_batch
        self.steps=steps;self.seed=seed;self.epoch=1
    def set_epoch(self,epoch):
        if not isinstance(epoch,int) or epoch<1:raise ValueError('epoch must be positive')
        self.epoch=epoch
    def __len__(self):return self.steps
    def __iter__(self):
        def stream(size,salt):
            g=torch.Generator().manual_seed(self.seed+1000003*self.epoch+salt)
            while True:
                yield from torch.randperm(size,generator=g).tolist()
        old=stream(self.old_count,17);new=stream(self.new_count,29)
        mix=torch.Generator().manual_seed(self.seed+1000003*self.epoch+47)
        for _ in range(self.steps):
            def take_unique(stream,count):
                chosen=[];seen=set()
                while len(chosen)<count:
                    value=next(stream)
                    if value not in seen:chosen.append(value);seen.add(value)
                return chosen
            indices=take_unique(old,self.old_per_batch)+[self.old_count+j for j in take_unique(new,self.new_per_batch)]
            # Do not expose old/new domain by a fixed within-batch position.
            order=torch.randperm(len(indices),generator=mix).tolist()
            yield [indices[j] for j in order]
