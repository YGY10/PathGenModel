import copy
import numpy as np
import pytest
from scripts.build_handdrawn_multiguide import deform,PROFILES,AMPLITUDES,validate
from infer import prepare_sample,encode_input


def test_profiles_bound_shape_preserve_start_and_exit_without_duplicates():
    x=np.linspace(0,85,1001);dense=np.c_[x,2*np.sin(x/45)]
    original=dense.copy();seen=set()
    for profile in PROFILES:
        for amp in AMPLITUDES:
            guide,info=deform(dense,profile,amp)
            np.testing.assert_array_equal(guide[0],dense[0])
            assert info['max_local_normal_displacement_m']<=abs(amp)+1e-10
            assert info['source_exit_geometry_preserved']
            assert info['deformed_length_m']>=80
            steps=np.linalg.norm(np.diff(guide,axis=0),axis=1)
            assert steps.min()>.97 and steps.max()<=1.001
            key=np.round(guide,6).tobytes();assert key not in seen;seen.add(key)
    assert len(seen)==20
    np.testing.assert_array_equal(dense,original)


def test_short_sources_fail_instead_of_stretching():
    with pytest.raises(ValueError,match='no extrapolation'):
        deform(np.array([[0.,0.],[79.,0.]]),'plateau',.4)


def test_only_guide_tensor_changes_and_fixed_field_edits_are_rejected():
    guide=np.c_[np.arange(81),np.zeros(81)].tolist()
    raw=dict(id='test',navigation='straight',reference_line=guide,gt_path=guide,
        lane_markings=[dict(id='line',points=[[0.,2.],[80.,2.]],color='white',line_style='solid',confidence=.9)],
        road_boundaries=[],stop_lines=[],crosswalks=[])
    base=encode_input(prepare_sample(raw),32,32)
    candidate,_=deform(np.c_[np.linspace(0,85,851),np.zeros(851)],'early_bend',.4)
    row=copy.deepcopy(raw);row['reference_line']=candidate.tolist()
    report=validate(raw,base,row,candidate)
    assert report['changed_encoded_keys']==['guide']
    row['navigation']='left'
    with pytest.raises(ValueError,match='Modified fixed field'):
        validate(raw,base,row,candidate)
