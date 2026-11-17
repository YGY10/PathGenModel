import copy,json
import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset,DataLoader
from Dataset.replay import ReplayDataset,MixedReplayBatchSampler
from scripts.train_handdrawn_pilot import CachedDataset,summarize,selection_guard_passes


def test_every_batch_is_exact_ratio_deterministic_and_epoch_resumable():
    sampler=MixedReplayBatchSampler(40,5,14,2,steps=12,seed=42)
    sampler.set_epoch(3);a=list(sampler)
    assert a==list(sampler)
    resumed=MixedReplayBatchSampler(40,5,14,2,steps=12,seed=42);resumed.set_epoch(3)
    assert a==list(resumed)
    for batch in a:
        assert len(batch)==16 and len(set(batch))==16
        assert sum(i<40 for i in batch)==14
        assert sum(i>=40 for i in batch)==2
    sampler.set_epoch(4);assert list(sampler)!=a
    with pytest.raises(ValueError):MixedReplayBatchSampler(13,120)


def sample():
    p=np.c_[np.arange(81),np.zeros(81)].tolist()
    return dict(id='sample',world_id='old_world',navigation='straight',gt_path=p,reference_line=p,
        lane_markings=[dict(id='line',points=[[0,2],[80,2]],confidence=.9,color='white',line_style='solid')],
        road_boundaries=[],stop_lines=[],crosswalks=[],metadata=dict(scene_type='intersection',pose_name='entry'))


def test_lazy_old_and_cached_new_collate_with_same_tensor_schema(tmp_path):
    oldrow=sample();path=tmp_path/'old.jsonl';path.write_text(json.dumps(oldrow)+'\n')
    old=ReplayDataset(path);cached=CachedDataset([oldrow])
    for key in old[0]:torch.testing.assert_close(old[0][key],cached[0][key],rtol=0,atol=0)
    newrow=copy.deepcopy(oldrow);newrow['gt_valid_mask']=[False]*5+[True]*76
    new=CachedDataset([newrow]);batch=next(iter(DataLoader(ConcatDataset([old,new]),batch_size=2)))
    assert batch['gt_valid_mask'].shape==(2,81)
    assert batch['gt_valid_mask'][0].all() and not batch['gt_valid_mask'][1,:5].any()


def test_old_validation_metrics_support_metadata_and_guard_rejects_forgetting():
    row=sample();result=summarize(np.array([row['gt_path']]),[row])
    assert result['ade_valid_m']==0
    assert result['by_prototype']=={}
    assert result['by_scene_type']['intersection']['samples']==1
    assert result['by_pose']['entry']['samples']==1
    assert selection_guard_passes(.249,.239,.05)
    assert not selection_guard_passes(.496,.239,.05)
