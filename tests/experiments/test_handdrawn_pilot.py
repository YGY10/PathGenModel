import numpy as np
import torch
from Model.losses import PathLoss
from scripts.train_handdrawn_pilot import summarize
from scripts.build_handdrawn_pose_dataset import prepare_general,frame
from scripts.build_prototype_families import SPECS
from pathlib import Path


def test_pilot_loss_and_metrics_exclude_inferred_gt_points():
    target=torch.zeros(1,81,2);pred=target.clone();valid=torch.ones(1,81,dtype=torch.bool);valid[:,71:]=False
    pred[:,71:]=1000
    assert PathLoss()(pred,target,valid_mask=valid)['total'].item()==0
    row=dict(gt_path=target[0].tolist(),reference_line=target[0].tolist(),gt_valid_mask=valid[0].tolist(),prototype_id='07',pose_distance_m=10.)
    summary=summarize(pred.numpy(),[row])
    assert summary['ade_valid_m']==0
    assert summary['last_valid_point_error_m']==0
    pred[:,20]=1
    assert PathLoss()(pred,target,valid_mask=valid)['total'].item()>0


def test_general_pose_preserves_box_shape_and_zero_input():
    root=Path(__file__).resolve().parents[2]/'outputs/scene_editor'
    source=next(p.parent for p in root.glob('*/input.json') if p.parent.name.endswith(SPECS[1][0]))
    prepared=prepare_general(source)
    zero,_=frame(prepared,0.)
    for field in ('lane_markings','road_boundaries','stop_lines','crosswalks','gt_path','reference_line'):
        assert zero[field]==prepared[0][field]
    moved,info=frame(prepared,5.)
    for field in ('stop_lines','crosswalks'):
        assert len(moved[field])==len(prepared[0][field])
        for before,after in zip(prepared[0][field],moved[field]):
            a=np.asarray(before['points']);b=np.asarray(after['points'])
            np.testing.assert_allclose(np.linalg.norm(np.diff(a,axis=0),axis=1),np.linalg.norm(np.diff(b,axis=0),axis=1),atol=1e-9)
