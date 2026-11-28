"""Controls for paired road interventions, not claims of reconstructed truth."""
import copy

import numpy as np
from scripts.build_urban_road_response_preview import (
    frame, jacobian, road_variant, transform_box, warp,
)


def geometry():
    x = np.linspace(0., 90., 901)
    gt = np.c_[x, -.05*x]
    return gt, frame(gt)


def test_shared_smooth_warp_fixes_entry_and_translates_exit_without_collapsing_lanes():
    gt, spec = geometry()
    entry = np.array([[0., -2.], [3., 1.]])
    np.testing.assert_array_equal(warp(entry, 1., spec), entry)
    # Outside the transition, two 3.5m-spaced parallel curves translate together.
    far = np.array([[85., -3.], [90., -3.]])
    neighbor = far + [0., 3.5]
    np.testing.assert_allclose(warp(far, 1., spec)-far,
                               np.tile(spec['exit_normal'], (2,1)))
    np.testing.assert_allclose(warp(neighbor, 1., spec)-warp(far, 1., spec),
                               neighbor-far)
    p = np.array([30., 1.]); delta = 1e-5
    numerical = np.column_stack([(warp(p+np.eye(2)[i]*delta, 1., spec)-
                                   warp(p-np.eye(2)[i]*delta, 1., spec))/(2*delta)
                                  for i in range(2)])
    np.testing.assert_allclose(jacobian(p, 1., spec), numerical, atol=1e-8)
    assert np.linalg.det(jacobian(p, 1., spec)) > .9


def test_box_rigid_motion_keeps_distances_and_rectangle_angles():
    _, spec = geometry()
    p = np.array([[30.,-2.],[31.,-2.],[31.,3.],[30.,3.]])
    q = transform_box(p, -1., spec)
    np.testing.assert_allclose(np.linalg.norm(p[:,None]-p[None,:],axis=-1),
                               np.linalg.norm(q[:,None]-q[None,:],axis=-1))
    assert abs((q[1]-q[0]) @ (q[2]-q[1])) < 1e-10
    np.testing.assert_allclose(q.mean(0), warp(p.mean(0), -1., spec))


def test_road_change_preserves_guide_nav_gaps_semantics_and_original():
    gt, spec = geometry()
    raw = dict(navigation='right', reference_line=np.c_[np.arange(81),np.zeros(81)].tolist(),
               gt_path=gt[::10][:81].tolist(),
               lane_markings=[dict(id='before',points=[[0.,2.],[5.,2.]],confidence=.83),
                              dict(id='after',points=[[65.,2.],[85.,2.]],confidence=.77)],
               road_boundaries=[],stop_lines=[],crosswalks=[])
    before = copy.deepcopy(raw)
    changed = road_variant(raw, gt, 1., spec)
    assert raw == before
    assert changed['navigation'] == raw['navigation']
    assert changed['reference_line'] == raw['reference_line']
    assert [o['id'] for o in changed['lane_markings']] == ['before','after']
    assert [o['confidence'] for o in changed['lane_markings']] == [.83,.77]
    assert changed['gt_path'] != raw['gt_path']
    assert changed['gt_path'][0] == [0., 0.]
    assert road_variant(raw, gt, 0., spec) == raw
