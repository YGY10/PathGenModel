import copy
import numpy as np
from scripts.build_prototype_families import perception, warp, physical_hypothesis


def sample():
    return dict(navigation='straight',reference_line=[[0.,0.],[80.,0.]],
                lane_markings=[dict(id='far',points=[[0.,30.],[80.,30.]],line_style='solid')],
                road_boundaries=[],stop_lines=[],crosswalks=[])


def test_perception_is_reproducible_preserves_labels_and_source():
    row=sample();before=copy.deepcopy(row)
    a,events=perception(row,1109)
    assert (a,events)==perception(row,1109)
    assert row==before
    assert a['reference_line']==row['reference_line']
    assert a['navigation']==row['navigation']
    assert a['lane_markings']
    for obj in a['lane_markings']:
        assert np.min(np.asarray(obj['points'])[:,1])>22
    assert events


def test_warp_preserves_origin_and_orientation():
    p=np.array([[0.,0.],[20.,3.],[80.,6.]])
    q=warp(p,.05)
    np.testing.assert_array_equal(q[0],[0.,0.])
    assert np.all(np.diff(q[:,0])>0)
    np.testing.assert_array_equal(p,[[0.,0.],[20.,3.],[80.,6.]])


def test_boundary_hypothesis_preserves_gaps_and_does_not_relabel_gt():
    row=sample();row['lane_markings'].append(dict(id='separate',points=[[90.,30.],[100.,30.]]))
    result=physical_hypothesis(row)
    assert len(result['lane_markings'])==2
    assert result['reference_line']==row['reference_line']
    assert result['lane_markings'][0]['points'][-1][0]<result['lane_markings'][1]['points'][0][0]
