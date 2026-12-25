"""Differentiable shortfall from observed curb/solid finite segments.

A training proxy at path stations and their midpoints, not a hard continuous
geometry certificate. No extra penalty beyond the requested minimum distance.
"""
import torch


def observed_clearance_loss(path, batch, valid):
    xy=batch['bev_points'][...,:2]
    attr=batch['polyline_attr']
    mask=batch['point_mask'].bool()
    curb=attr[...,1]>.5
    hard=curb | ((attr[...,0]>.5)&(attr[...,7]>.5))
    active=hard[...,None]&mask[...,:-1]&mask[...,1:]
    start=xy[...,:-1,:].flatten(1,2)
    vec=(xy[...,1:,:]-xy[...,:-1,:]).flatten(1,2)
    cap=(vec*vec).sum(-1).clamp_min(1e-7)
    margin=torch.where(curb,1.5,1.)[...,None].expand_as(active).flatten(1,2)
    # The network clamps station zero. Do not backpropagate on that fixed
    # point or its first link; final offline geometry checks still include it.
    q=torch.cat([path[:,1:],.5*(path[:,1:-1]+path[:,2:])],dim=1)
    keep=torch.cat([valid[:,1:],valid[:,1:-1]&valid[:,2:]],dim=1).bool()
    delta=q[:,:,None,:]-start[:,None,:,:]
    frac=(delta*vec[:,None]).sum(-1)/cap[:,None,:]
    dist=((delta-frac.clamp(0,1)[...,None]*vec[:,None]).square().sum(-1)+1e-8).sqrt()
    short=(margin[:,None,:]-dist).relu().masked_fill(~active.flatten(1,2)[:,None,:],0.)
    cost=short.amax(-1).square().masked_fill(~keep,0.)
    mean=cost.sum(1)/keep.sum(1).clamp_min(1)
    k=min(8,cost.shape[-1])
    worst=cost.topk(k,dim=1).values.sum(1)/keep.sum(1).clamp(min=1,max=k)
    return (.5*mean+.5*worst).mean()
