import numpy as np
from scripts.analyze_handdrawn_pilot_geometry import crossings,indexed_errors


def test_cross_section_is_orientation_independent_and_reports_multiple_hits():
    p=np.array([[0.,1.],[10.,1.]])
    assert crossings(p,np.array([5.,0.]),np.array([1.,0.]))==[1.]
    assert crossings(p[::-1],np.array([5.,0.]),np.array([1.,0.]))==[1.]
    folded=np.array([[0.,1.],[10.,1.],[0.,-1.]])
    assert len(crossings(folded,np.array([5.,0.]),np.array([1.,0.])))==2


def test_along_route_index_error_is_not_lateral_path_error():
    gt=np.c_[np.arange(81.),np.zeros(81)]
    pred=gt+[2.,0.]
    result=indexed_errors(np.array([pred]),[dict(gt_path=gt.tolist(),gt_valid_mask=[True]*81)])[0]
    assert result['ade_m']==2.
    assert result['mean_abs_longitudinal_m']==2.
    assert result['mean_abs_lateral_m']==0.
    assert crossings(pred,np.array([40.,0.]),np.array([1.,0.]))==[0.]
