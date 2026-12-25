import copy
import numpy as np

from Dataset.transition_guide import rebuild_transition_guide
from Scenario.build_lane_transition import (
    make_urban_world, build_samples, independent_guide_offsets, URBAN_PRESETS,
)
from Scenario.build_dataset_v4 import DEFAULT_QUALITIES
from scripts.train_urban_road_pairs import observed_geometry, selection_key


def test_offsets_independent_and_deterministic():
    offsets = np.array([independent_guide_offsets(seed,.9) for seed in range(500)])
    assert abs(np.corrcoef(offsets.T)[0,1]) < .15
    assert np.abs(offsets).max() <= .9
    assert independent_guide_offsets(42,.9) == independent_guide_offsets(42,.9)


def test_rebuild_legacy_without_gt_or_perception_dependency():
    cfg, world, routes = make_urban_world(44000000,URBAN_PRESETS[0])
    rows = build_samples(cfg,world,routes,{"clean": DEFAULT_QUALITIES["clean"]})
    row = copy.deepcopy(rows[0])
    row["metadata"].pop("guide_start_offset_m")
    original = copy.deepcopy(row)
    repaired = rebuild_transition_guide(row)
    assert row == original
    assert repaired["gt_path"] == row["gt_path"]
    assert repaired["lane_markings"] == row["lane_markings"]
    assert repaired["road_boundaries"] == row["road_boundaries"]
    assert repaired["navigation"] == row["navigation"]
    assert repaired["reference_line"] != row["reference_line"]
    modified = dict(row,gt_path=[[999.,999.]],lane_markings=[],road_boundaries=[])
    assert rebuild_transition_guide(modified)["reference_line"] == repaired["reference_line"]
    assert rebuild_transition_guide(repaired) == repaired
    other = copy.deepcopy(rows[1])
    other["metadata"].pop("guide_start_offset_m")
    result = rebuild_transition_guide(other)
    assert result["metadata"]["guide_start_offset_m"] == repaired["metadata"]["guide_start_offset_m"]
    assert result["metadata"]["guide_offset_m"] == repaired["metadata"]["guide_offset_m"]


def test_observed_geometry_and_selection():
    row = dict(road_boundaries=[{"points":[[0,-2],[10,-2]]}],
               lane_markings=[{"line_style":"solid","points":[[0,2],[10,2]]}])
    x=np.arange(11.)
    path=np.c_[x,0*x]
    short,cross,kappa=observed_geometry(path,row)
    assert short==0 and not cross and kappa==0
    path[:,1]=x/2
    assert observed_geometry(path,row)[1]
    good=dict(joint_target_clear_fraction=.8,observed_crossing_fraction=.05,
              road_response_gain=.9,guide_output_spread_m=.3,ade_valid_m=.5)
    bad=dict(good,joint_target_clear_fraction=.4,ade_valid_m=.01)
    assert selection_key(good)>selection_key(bad)
