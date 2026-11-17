from pathlib import Path
import copy
import numpy as np
from scripts.build_pose_observation_preview import prepare,generate_frame,world_from_local,check_frame,FIELDS

SOURCE=Path(__file__).resolve().parents[1]/'outputs/scene_editor/20261107_230037_043598'


def test_zero_pose_preserves_input_and_forward_short_stubs_disappear():
    prepared=prepare(SOURCE);before=copy.deepcopy(prepared[0])
    zero,zi=generate_frame(prepared,0.)
    for key in FIELDS+('gt_path','reference_line','navigation'):
        assert zero[key]==before[key]
    forward,fi=generate_frame(prepared,10.)
    invisible={e['source_id'] for e in fi['events'] if not e['visible']}
    assert {'line_2','line_3'}<=invisible
    assert any(f['source_id']=='curb_1' and any(f['inferred_mask']) for f in fi['fragments'])
    assert not any(any(f['inferred_mask']) for f in zi['fragments'])
    assert check_frame(forward,fi)['no_truncation']
    assert prepared[0]==before


def test_shared_world_route_and_inverse_transforms():
    prepared=prepare(SOURCE)
    row0,info0=generate_frame(prepared,0.)
    row5,info5=generate_frame(prepared,5.)
    gt5=world_from_local(row5['gt_path'],np.array(info5['position_world']),info5['yaw_rad'])
    np.testing.assert_allclose(gt5[:76],row0['gt_path'][5:],atol=1e-6)
    assert any(info5['gt_inferred_mask'])
    back,bi=generate_frame(prepared,-5.)
    assert all(bi['gt_inferred_mask'][:5])
    np.testing.assert_allclose(back['gt_path'][0],[0,0],atol=1e-9)
    for f in info5['fragments']:
        np.testing.assert_allclose(world_from_local(f['local_points'],np.array(info5['position_world']),info5['yaw_rad']),f['world_points'],atol=1e-8)


def test_pose_observations_are_deterministic():
    prepared=prepare(SOURCE)
    assert generate_frame(prepared,5.)==generate_frame(prepared,5.)


def test_backward_entry_is_joint_lane_and_assumed_body_does_not_cross():
    from shapely.geometry import Point,LineString,box
    prepared=prepare(SOURCE)
    row,info=generate_frame(prepared,-5.)
    boundaries={o['source_id']:LineString(o['points']) for o in row['lane_markings']}
    body=box(-2.25,-.9,2.25,.9)
    for key in ('line_1','line_2'):
        assert boundaries[key].distance(Point(0,0))>1.5
        assert not boundaries[key].intersects(body)
    assert not check_frame(row,info)['backward_entry_check']['assumed_body_crosses_boundary']
    # Changes to inferred upstream boundaries leave supplied points untouched.
    for definition in prepared[-1]:
        start_index=int(np.argmin(np.linalg.norm(definition['extended']-definition['points'][0],axis=1)))
        np.testing.assert_array_equal(definition['extended'][start_index:start_index+len(definition['points'])],definition['points'])


def test_previously_approved_forward_poses_preserve_geometry():
    from scripts.build_pose_observation_preview import extend,unit
    prepared=prepare(SOURCE)
    legacy=copy.deepcopy(prepared)
    tangent=unit(legacy[1]['gt'][1]-legacy[1]['gt'][0])
    for definition in legacy[-1]:
        definition['extended'],definition['origin']=extend(
            definition['points'],definition['back_extent_m'],definition['front_extent_m'],tangent)
    for distance in (0.,5.,10.):
        prior,_=generate_frame(legacy,distance)
        row,_=generate_frame(prepared,distance)
        for key in ('gt_path','reference_line'):
            np.testing.assert_allclose(row[key],prior[key],atol=1e-9,rtol=0)
        for field in FIELDS:
            assert len(row[field])==len(prior[field])
            for a,b in zip(row[field],prior[field]):
                np.testing.assert_allclose(a['points'],b['points'],atol=1e-9,rtol=0)
