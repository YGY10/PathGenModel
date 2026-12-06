import numpy as np
import pytest
from shapely.geometry import Point

from Dataset.audit_lane_visibility import transform
from scripts.diagnostics.analyze_corrections import classify_correction
from scripts.diagnostics.diagnose_paths import components, tangent, to_world, target_lane_polygon
from scripts.diagnostics.diagnose_pose_progression import at_world_stations, observed_support
from scripts.diagnostics.visualize_regressions import rank_regressions


def test_categories_and_longitudinal_bias():
    guide = np.column_stack([np.arange(81.), np.zeros(81)])
    gt = guide.copy()
    gt[1:, 1] = 1.
    for amount, expected in [(2., 'overshoot'), (.3, 'undershoot'), (-.3, 'wrong_direction')]:
        pred = guide.copy()
        pred[1:, 1] = amount
        result = classify_correction(guide, gt, pred)
        assert result[expected]
        assert result['error_dominant'] == expected
        assert sum(result[k] for k in ('overshoot', 'undershoot', 'wrong_direction', 'unnecessary')) == 1
    pred = guide.copy()
    pred[1:, 0] -= .2
    result = classify_correction(guide, guide, pred)
    assert result['longitudinal_dominant']
    assert result['error_dominant'] == 'longitudinal'
    pred[1:, 1] = .3
    assert classify_correction(guide, guide, pred)['unnecessary']


def test_minimum_extent_and_exact_match():
    guide = np.column_stack([np.arange(81.), np.zeros(81)])
    assert classify_correction(guide, guide, guide)['error_dominant'] == 'small_or_mixed_lateral_error'
    pred = guide.copy()
    pred[1:20, 1] = 1.
    assert not classify_correction(guide, guide, pred)['unnecessary']
    pred[20, 1] = 1.
    assert classify_correction(guide, guide, pred)['unnecessary']


def test_signed_residual_frame_and_world_roundtrip():
    guide = np.column_stack([np.arange(5.), np.zeros(5)])
    direction = tangent(guide)
    delta = np.tile([-0.2, 0.5], (5, 1))
    np.testing.assert_allclose(components(delta, direction), delta)
    md = {'heading_rad': .7, 'ego_world_xy': [12., -30.]}
    np.testing.assert_allclose(transform(to_world(guide, md), md['ego_world_xy'], md['heading_rad']), guide, atol=1e-12)


def test_target_lane_polygon_uses_lane_identity():
    world = {'metadata': {'lane_width_m': 3.5, 'entry_distances_m': [10.] * 4, 'arm_length_m': 180.,
                          'arm_warp': {'angle_deg': [0.] * 4, 'lateral_m': [0.] * 4,
                                       'start_m': 13., 'full_m': 65.}}}
    polygon = target_lane_polygon(world, {'exit_arm': 1, 'exit_lane_index': 1})
    assert polygon.covers(Point(20., -5.25))
    assert not polygon.covers(Point(20., -1.75))
    assert not polygon.covers(Point(5., -5.25))


def test_same_world_station_and_longitudinal_error_preserved():
    stations=np.arange(140.,161.)
    for ego_s in (100.,108.,113.):
        metadata={'ego_route_s_m':ego_s,'ego_world_xy':[ego_s,0.],'heading_rad':0.}
        gt=np.column_stack((np.arange(81.),np.zeros(81)))
        pred=gt+np.array([5.,2.])
        expected=np.column_stack((stations,np.zeros(len(stations))))
        np.testing.assert_allclose(at_world_stations(gt,metadata,stations),expected)
        error=at_world_stations(pred,metadata,stations)-expected
        np.testing.assert_allclose(error,np.tile([5.,2.],(len(stations),1)))
    with pytest.raises(ValueError,match='outside'):
        at_world_stations(gt,metadata,np.array([100.,200.]))


def test_support_uses_actual_sources_and_encoded_geometry():
    x=np.arange(3.,31.)
    expected={'left':np.column_stack((x,np.full_like(x,1.75))),
              'right':np.column_stack((x,np.full_like(x,-1.75)))}
    md={'ego_world_xy':[0.,0.],'heading_rad':0.}
    left=('lane_marking',{'source_id':'left','points':[[0,1.75],[40,1.75]]})
    right=('road_boundary',{'source_id':'right','points':[[0,-1.75],[40,-1.75]]})
    mask=observed_support(expected,[left],md,1.25)
    assert mask[0].all() and not mask[1].any()
    assert observed_support(expected,[left,right],md,1.25).all()
    wrong=('lane_marking',{'source_id':'unrelated','points':left[1]['points']})
    assert not observed_support(expected,[wrong],md,1.25).any()


def test_rank_by_deterioration_not_absolute_error():
    rows = [dict(index=0, ade_m=3., guide_ade_m=4., fde_m=5., guide_fde_m=3.),
            dict(index=1, ade_m=1., guide_ade_m=.2, fde_m=.5, guide_fde_m=1.),
            dict(index=2, ade_m=2., guide_ade_m=1.8, fde_m=1., guide_fde_m=1.),
            dict(index=3, ade_m=1., guide_ade_m=1., fde_m=1., guide_fde_m=1.)]
    assert [r['index'] for r in rank_regressions(rows)] == [1, 2]
    assert [r['index'] for r in rank_regressions(rows, 'fde')] == [0]
    assert rank_regressions(rows, tolerance_m=1.) == []
    with pytest.raises(ValueError):
        rank_regressions(rows, tolerance_m=-1.)
