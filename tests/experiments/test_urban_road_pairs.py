"""Physical intervention, supervision isolation and matched evaluation checks."""
import copy,json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset,DataLoader
from scripts.build_urban_road_pairs import make_family,validate,shear
from scripts.train_urban_road_pairs import paired_metrics,preflight,registered_success
from scripts.train_handdrawn_pilot import CachedDataset
from Dataset.dataset import encode_sample
from Dataset.replay import ReplayDataset,MixedReplayBatchSampler


@pytest.fixture(scope='module')
def families():
    return {kind:make_family(kind,seed,kind,[-.8,.8],[-.25,0,.25],['clean','fragmented'])
            for kind,seed in [('junction_left',261117),('junction_straight',271117),('addition_right',311117)]}


def test_shared_guide_roads_change_and_fixed_road_guides_preserve_gt(families):
    for rows,controls,labels,worlds in families.values():
        assert validate(rows,labels)['samples']==24
        assert len(worlds)==2
        changed=0
        for row,control in zip(rows,controls):
            assert {k:v for k,v in row.items() if k!='reference_line'}=={k:v for k,v in control.items() if k!='reference_line'}
            changed+=row['reference_line']!=control['reference_line']
        assert changed>0


def test_invertible_road_shear_and_stationary_incoming_ego():
    p=np.array([[0,0],[20,30],[70,10],[-50,5]],float);axis=np.array([0,1.])
    result=shear(p,1.2,axis,10,30)
    np.testing.assert_allclose(result@axis,p@axis,atol=1e-12)
    np.testing.assert_allclose(shear(result,-1.2,axis,10,30),p,atol=1e-12)
    np.testing.assert_array_equal(result[0],p[0])


def test_labels_and_family_identity_never_enter_features(families):
    row=families['junction_left'][0][0];changed=copy.deepcopy(row)
    changed['gt_path']=np.zeros((81,2)).tolist();changed['family_id']='different'
    changed['metadata']['road_amplitude_m']=999;changed['metadata']['truth_key']='other'
    a,b=encode_sample(row),encode_sample(changed)
    for key in a:
        if key!='gt_path':torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_response_and_guide_metrics_distinguish_truth_from_guide_copy(families):
    for rows,_,labels,_ in families.values():
        gt=np.array([r['gt_path'] for r in rows]);guide=np.array([r['reference_line'] for r in rows])
        truth=paired_metrics(gt,rows,labels);copier=paired_metrics(guide,rows,labels)
        assert truth['ade_valid_m']==0 and truth['centerline_outside_case_fraction']==0
        assert truth['road_response_gain']==pytest.approx(1.) and truth['guide_output_spread_m']==0
        assert truth['exit_section_coverage']==1 and truth['target_exit_band_outside_fraction']==0
        assert abs(copier['road_response_gain'])<1e-10
        assert copier['guide_output_spread_m']>.1
        short=paired_metrics(np.zeros_like(gt),rows,labels)
        assert short['road_response_gain'] is None and short['exit_section_coverage']==0


def test_preflight_refuses_missing_old_data_and_same_named_wrong_weights(tmp_path):
    checkpoint=tmp_path/'best.pt';checkpoint.write_bytes(b'old checkpoint')
    cfg=dict(data_dir=str(tmp_path/'data'),init_checkpoint=str(checkpoint),expected_init_sha256='0'*64,
             replay=dict(path=str(tmp_path/'old_train.jsonl'),old_per_batch=12,new_per_batch=4),
             old_val_path=str(tmp_path/'old_val.jsonl'),batch_size=16)
    result=preflight(cfg)
    assert not result['ready']
    assert any('SHA mismatch' in issue for issue in result['issues'])
    assert any('Missing old_train' in issue for issue in result['issues'])
    assert list(tmp_path.iterdir())==[checkpoint]


def test_actual_old_new_batch_accepts_unchanged_loss_and_backward(tmp_path,families):
    from Model.pathgen_model_v1 import ModelConfig,PathGenModel
    from Model.losses import PathLoss
    torch.set_num_threads(1)
    rows=families['junction_straight'][0]
    path=tmp_path/'old.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows[:4]))
    old=ReplayDataset(path);new=CachedDataset(rows)
    sampler=MixedReplayBatchSampler(len(old),len(new),2,2,1,42)
    batch=next(iter(DataLoader(ConcatDataset([old,new]),batch_sampler=sampler)))
    model=PathGenModel(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,ff_dim=64,dropout=0.))
    loss=PathLoss()(model.forward_batch(batch),batch['gt_path'],valid_mask=batch['gt_valid_mask'])['total']
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_missing_geometry_response_cannot_pass_success_criteria():
    m=dict(ade_valid_m=.1,road_response_gain=None,exit_section_coverage=0,centerline_outside_case_fraction=0,guide_output_spread_m=0)
    c=dict(ade_improvement_min_fraction=.2,response_gain_min=.7,response_gain_max=1.3,outside_case_fraction_max=.05,
           guide_output_spread_max_m=.2,old_ade_relative_increase_max=.05)
    assert not registered_success(m,dict(ade_valid_m=1),dict(ade_valid_m=.2),dict(ade_valid_m=.2),c)
