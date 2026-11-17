import copy
import numpy as np
from shapely.geometry import Polygon,LineString
from scripts.build_physical_road_preview import KINDS,make_world,guide_for,observe


def test_world_routes_are_contained_and_do_not_depend_on_observation():
    for seed in (91109,91211,91333):
        for kind,_,nav in KINDS:
            world,gt=make_world(kind,seed);before=copy.deepcopy(world)
            assert Polygon(world['road_polygon']).covers(LineString(gt))
            assert gt.shape==(81,2)
            np.testing.assert_allclose(gt[0],0,atol=1e-8)
            guide,_=guide_for(world,seed+100)
            first,events=observe(world,guide,nav,seed+200)
            assert (first,events)==observe(world,guide,nav,seed+200)
            assert world==before
            changed,_=guide_for(world,seed+300)
            second,_=observe(world,changed,nav,seed+200)
            for field in ('lane_markings','road_boundaries','stop_lines','crosswalks'):
                assert first[field]==second[field]
            assert first['reference_line']!=second['reference_line']


def test_addition_targets_share_physical_boundaries_and_reach_legal_slots():
    worlds=[make_world(kind,91112)[0] for kind in ('addition_left','addition_straight','addition_right')]
    assert worlds[0]['elements']==worlds[1]['elements']==worlds[2]['elements']
    assert worlds[0]['road_polygon']==worlds[1]['road_polygon']==worlds[2]['road_polygon']
    lanes=[w['topology']['target_lane'] for w in worlds]
    assert lanes[0]<lanes[1]<lanes[2]
    for w in worlds:
        assert w['parameters']['exit_lanes']>w['parameters']['entry_lanes']
        assert w['parameters']['transition_length_m']>=35
        assert w['parameters']['transition_length_m']<=50


def test_junction_curbs_follow_union_boundary_instead_of_crossing_opening():
    for kind in ('junction_left','junction_straight','junction_right'):
        world,_=make_world(kind,91110)
        road=Polygon(world['road_polygon'])
        curbs=[obj for obj in world['elements'] if obj['field']=='road_boundaries']
        assert any(obj['id'].startswith('cross_curb') for obj in curbs)
        for obj in curbs:
            assert LineString(obj['points']).difference(road.boundary.buffer(1e-4)).length<1e-3
