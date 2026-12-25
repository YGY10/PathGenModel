import torch
import pytest
from Model.clearance_loss import observed_clearance_loss


def test_margin_penalty_only_for_real_shortfall():
    b={'bev_points':torch.zeros(1,2,3,6),'polyline_attr':torch.zeros(1,2,10),
       'point_mask':torch.zeros(1,2,3,dtype=torch.bool)}
    b['point_mask'][:,0,:]=True
    b['bev_points'][0,0,:,0]=torch.tensor([0.,5.,10.])
    b['polyline_attr'][0,0,1]=1.  # curb
    p=torch.tensor([[[0.,2.],[1.,2.],[2.,2.],[3.,2.]]],requires_grad=True)
    v=torch.ones(1,4,dtype=torch.bool)
    assert observed_clearance_loss(p,b,v).item()==0
    close=p.detach().clone();close[...,1]=1.;close.requires_grad_()
    loss=observed_clearance_loss(close,b,v)
    assert loss.item()==pytest.approx(.25,abs=1e-5)
    loss.backward()
    assert torch.isfinite(close.grad).all() and torch.all(close.grad[0,1:,1]<0)
    b['polyline_attr'].zero_()
    b['polyline_attr'][0,0,0]=1.  # dashed / unclassified line, not hard
    assert observed_clearance_loss(close,b,v).item()==0
    b['polyline_attr'][0,0,7]=1. # solid
    assert observed_clearance_loss(close,b,v).item()==0
    b['point_mask'].zero_()
    assert observed_clearance_loss(close,b,v).item()==0
