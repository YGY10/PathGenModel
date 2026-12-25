import copy
import json
from pathlib import Path

import pytest
import torch

from scripts.run_urban_response_ab import arm_config
from scripts.urban_response import PairedReplayBatchSampler, road_pairs, response_loss


def test_pairs_follow_identity_and_share_guide():
    def row(group, shift):
        return dict(prototype_family='f', navigation='left', reference_line=[[0, 0], [1, 0]],
                    gt_path=[[0, 0], [1, shift]], gt_valid_mask=[True, True],
                    metadata=dict(road_pair_group=group, road_amplitude_m=shift, pose_name='entry',
                                  guide_variant=0, quality='clean', kind='junction_left'))
    rows = [row('a', .8), row('b', -.8), row('b', .8), row('a', -.8)]
    assert road_pairs(rows) == [(3, 0), (1, 2)]
    with pytest.raises(ValueError, match='two'):
        road_pairs(rows[:-1])
    for key in ('navigation', 'reference_line', 'prototype_family'):
        invalid = copy.deepcopy(rows)
        invalid[0][key] = 'changed'
        with pytest.raises(ValueError, match='share'):
            road_pairs(invalid)


def test_paired_sampler_alignment_repeatability_and_resume():
    pairs = [(2*i+1, 2*i) for i in range(7)]
    sampler = PairedReplayBatchSampler(20, pairs, 12, 4, 12, 9042)
    first = list(sampler)
    sampler.set_epoch(2)
    assert list(sampler) != first
    sampler.set_epoch(1)
    assert list(sampler) == first
    for batch in first:
        assert len(set(batch)) == len(batch) == 16
        assert max(batch[:12]) < 20
        for i in (12, 14):
            assert (batch[i]-20, batch[i+1]-20) in pairs
    with pytest.raises(ValueError, match='even'):
        PairedReplayBatchSampler(20, pairs, 12, 3, 12, 9042)


def test_response_loss_mask_delta_gradient_and_old_rows():
    target = torch.zeros(6, 4, 2)
    target[3, :, 1] = 1.
    target[5, :, 0] = -1.
    valid = torch.ones(6, 4, dtype=torch.bool)
    valid[2, 1] = False
    target[2, 1] = torch.nan
    pred = torch.zeros_like(target, requires_grad=True)
    loss = response_loss(pred, target, valid, 4)
    assert loss.item() == pytest.approx(.25)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert not pred.grad[:2].any() and not pred.grad[:, 0].any() and not pred.grad[2:4, 1].any()
    assert pred.grad[2, 2, 1] > 0 and pred.grad[3, 2, 1] < 0
    assert pred.grad[4, 1, 0] < 0 and pred.grad[5, 1, 0] > 0
    shifted = target.nan_to_num() + 5.
    shifted[:2] += 100.
    assert response_loss(shifted, target, valid, 4).item() == 0.


def test_ab_only_changes_weight_and_destination():
    base = json.loads((Path(__file__).resolve().parents[2]/'configs/train_urban_response_ab.json').read_text())
    a, b = [arm_config(base, name) for name in ['A', 'B']]
    assert a.pop('output_dir') != b.pop('output_dir')
    assert a.pop('response_weight') == 0 < b.pop('response_weight')
    assert a == b and a['fixed_lr'] and a['architecture'] == 'v1'

def test_balanced_sampler_only_changes_new_pairs():
    kinds = ['junction_left','junction_right','junction_straight',
             'addition_left','addition_right','addition_straight']
    labels = [name for i,name in enumerate(kinds) for _ in range(i+2)]
    pairs = [(2*i,2*i+1) for i in range(len(labels))]
    control = PairedReplayBatchSampler(20,pairs,4,12,20,9042)
    balanced = PairedReplayBatchSampler(20,pairs,4,12,20,9042,pair_kinds=labels)
    first=list(balanced)
    for a,b in zip(control,first):
        assert a[:4]==b[:4]
        assert len(set(b))==16
        pair_ids=[]
        for lo,hi in zip(b[4::2],b[5::2]):
            assert hi==lo+1 and (lo-20)%2==0
            pair_ids.append((lo-20)//2)
        assert sorted(labels[i] for i in pair_ids)==sorted(kinds)
    balanced.set_epoch(2)
    assert list(balanced)!=first
    balanced.set_epoch(1)
    assert list(balanced)==first
    with pytest.raises(ValueError,match='equal'):
        PairedReplayBatchSampler(20,pairs,4,10,20,9042,pair_kinds=labels)

def test_region_balanced_response_keeps_quiet_signal():
    # Identical 1m changed region, but with different lengths of quiet suffix.
    for n in (5,15):
        target=torch.zeros(2,n,2)
        target[1,2:4,1]=1.
        valid=torch.ones(2,n,dtype=torch.bool)
        pred=torch.zeros_like(target,requires_grad=True)
        loss=response_loss(pred,target,valid,2,region_balance=True)
        assert loss.item()==pytest.approx(.75*.25)
        loss.backward()
        assert pred.grad[0,2,1]>0 and pred.grad[1,2,1]<0
        spurious=target.clone()
        spurious[1,-1,1]+=1.
        assert response_loss(spurious,target,valid,2,region_balance=True)>0
    # All active / all quiet pairs remain normalized.
    pred=torch.zeros(2,3,2)
    target=pred.clone();target[1,1:,1]=1.
    assert response_loss(pred,target,torch.ones(2,3,dtype=torch.bool),2,True).item()==pytest.approx(.25)
