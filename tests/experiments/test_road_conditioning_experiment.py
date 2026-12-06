"""Independent controls for fixed-input geometry supervision and metrics."""
import copy,json
from pathlib import Path
import numpy as np
import torch
from shapely.geometry import LineString,Polygon
from Dataset.dataset import encode_sample
from scripts.run_road_conditioning_experiment import (build_data,make_row,geometry_baseline,describe,EncodedDataset,exit_y)


def config():
    return json.loads((Path(__file__).resolve().parents[2]/'configs/road_conditioning_experiment_v1.json').read_text())


def test_guide_nav_constant_families_disjoint_and_gt_within_physical_road():
    c=config();c.update(train_families=3,val_families=2,test_families=2)
    rows,truth=build_data(c)
    guide=rows['train'][0]['reference_line'];families={k:{r['family_id'] for r in v} for k,v in rows.items()}
    assert not families['train']&families['val'] and not families['train']&families['test']
    assert not families['val']&families['test']
    for split in rows:
        for row,label in zip(rows[split],truth[split]):
            assert row['navigation']=='straight' and row['reference_line']==guide
            assert Polygon(label['road_polygon']).covers(LineString(row['gt_path']))
            g=np.array(row['gt_path']);np.testing.assert_array_equal(g[0],[0,0])
            steps=np.linalg.norm(np.diff(g,axis=0),axis=1)
            assert steps.min()>.99 and steps.max()<=1.00001
    assert rows==build_data(c)[0]


def test_no_label_or_amplitude_metadata_enters_model_features():
    row,_=make_row('family',2.,dict(width=3.5,start=12.,length=30.,bend=.05))
    original=encode_sample(row);changed=copy.deepcopy(row)
    changed['gt_path']=np.zeros((81,2)).tolist();changed['id']='other';changed['family_id']='other'
    second=encode_sample(changed)
    for key in original:
        if key!='gt_path':torch.testing.assert_close(original[key],second[key],rtol=0,atol=0)
    reflected,_=make_row('family',-2.,dict(width=3.5,start=12.,length=30.,bend=.05))
    encoded=encode_sample(reflected)
    torch.testing.assert_close(original['guide'],encoded['guide'],rtol=0,atol=0)
    assert not torch.equal(original['bev_points'],encoded['bev_points'])


def test_actual_encoded_boundaries_support_precise_geometric_baseline():
    c=config();c.update(train_families=2,val_families=2,test_families=2)
    rows,labels=build_data(c);dataset=EncodedDataset(rows['test'])
    pred=np.array([geometry_baseline(item) for item in dataset.items])
    m=describe(pred,rows['test'],labels['test'])
    assert m['ade_m']<.05
    assert .98<m['response_gain']<1.02
    assert m['centerline_outside_case_fraction']==0


def test_response_metric_detects_identical_output_despite_varying_road():
    c=config();c.update(train_families=1,val_families=1,test_families=2)
    rows,labels=build_data(c)
    guide=np.array([r['reference_line'] for r in rows['test']])
    result=describe(guide,rows['test'],labels['test'])
    assert abs(result['response_gain'])<1e-8
    assert result['ade_m']>.5
    assert result['centerline_outside_case_fraction']>0
    assert exit_y(np.array([[0.,0.],[80.,2.]]))==1.75


def test_trimming_only_empty_padding_preserves_predictions_and_gradients():
    from scripts.run_road_conditioning_experiment import compact_padding
    from Model.pathgen_model_v1 import ModelConfig,PathGenModel
    from Model.losses import PathLoss
    torch.set_num_threads(1);torch.manual_seed(7)
    row,_=make_row('family',2.,dict(width=3.5,start=12.,length=30.,bend=.05))
    item=encode_sample(row);batch={k:v.unsqueeze(0) for k,v in item.items()}
    compact=compact_padding(batch)
    assert compact['bev_points'].shape[1]==2
    torch.testing.assert_close(compact['guide'],batch['guide'],rtol=0,atol=0)
    model=PathGenModel(ModelConfig());model.eval()
    a=model.forward_batch(batch);loss=PathLoss()(a,batch['gt_path'])['total'];loss.backward()
    first={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    b=model.forward_batch(compact);PathLoss()(b,compact['gt_path'])['total'].backward()
    torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-5)
    for k,p in model.named_parameters():
        if p.grad is not None:torch.testing.assert_close(first[k],p.grad,rtol=3e-4,atol=3e-5)


def test_missing_exit_crossings_fail_registered_criteria_without_crashing():
    from scripts.run_road_conditioning_experiment import success
    c=config();c.update(train_families=1,val_families=1,test_families=1)
    rows,labels=build_data(c)
    short=np.tile(np.c_[np.linspace(0,20,81),np.zeros(81)],(len(rows['test']),1,1))
    result=describe(short,rows['test'],labels['test'])
    assert result['response_gain'] is None
    assert result['exit_cross_section_coverage']==0
    assert not success(dict(id=result,empty_id=result),c)
