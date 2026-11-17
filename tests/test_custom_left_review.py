import copy
import numpy as np
from scripts.review_custom_left_case import metrics


def fixture():
    x=np.arange(81,dtype=float)
    row=dict(reference_line=np.c_[x,np.full(81,-1.75)].tolist(),lane_markings=[
        dict(id=k,points=[[0,y],[80,y]]) for k,y in [('line_2',-3.5),('line_3',0),('line_1',3.5)]],
        road_boundaries=[dict(id='curb',points=[[0,5],[80,5]])])
    return row,x


def test_both_user_accepted_exit_bands_are_accepted():
    row,x=fixture();probes=np.array([[35,-1.75],[45,-1.75]])
    for offset,expected in [(-1.75,'line_2_to_line_3'),(1.75,'line_3_to_line_1')]:
        pred=np.c_[x,np.full(81,offset)];pred[0]=0
        m=metrics(row,pred,probes,np.array([1.,0.]))
        assert all(e['band']==expected for e in m['exit_sections'])


def test_input_ablation_keeps_original_reference_geometry_for_evaluation():
    row,x=fixture();removed=copy.deepcopy(row);removed['lane_markings']=[];removed['road_boundaries']=[]
    pred=np.c_[x,np.full(81,6.)];pred[0]=0
    m=metrics(removed,pred,np.array([[35,-1.75]]),np.array([1.,0.]),row['lane_markings'],row['road_boundaries'])
    assert m['predicted_centerline_crosses_observed_curbs']==['curb']
    assert m['exit_sections'][0]['band']=='outside_supplied_outer_markings'
