import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scene_editor import sample_guide
from scripts.prepare_urban_road_response_pilot import paired_rows, feature_fingerprint
from scripts.review_urban_road_response_pilot import paired_metrics, section_value

ROOT=Path(__file__).resolve().parents[1]


def source():
    x=np.linspace(0.,90.,901);gt=np.c_[x,-.04*x];guide=gt+[0,.1]
    raw=dict(navigation='straight',gt_path=sample_guide(gt),reference_line=sample_guide(guide),
             lane_markings=[],road_boundaries=[dict(id='left',points=(gt+[0,1.75]).tolist(),confidence=.9),
                                                dict(id='right',points=(gt-[0,1.75]).tolist(),confidence=.9)],
             stop_lines=[],crosswalks=[])
    return raw,dict(gt=gt,guide=guide)


@pytest.fixture(scope='module')
def pairs():
    raw,dense=source()
    return paired_rows(raw,dense,'test')


def test_ab_controls_match_guide_exposure_and_report_intentional_a_repeats(pairs):
    assert len(pairs['A'])==len(pairs['B'])==60
    assert len({feature_fingerprint(r) for r in pairs['A']})==20
    assert len({feature_fingerprint(r) for r in pairs['B']})==60
    for a,b in zip(pairs['A'],pairs['B']):
        assert a['reference_line']==b['reference_line']
        assert a['guide_variant']==b['guide_variant']
        assert a['navigation']==b['navigation']
        assert a['road_shift_m']==0


def test_perfect_geometry_response_and_constant_output_are_distinguished(pairs):
    rows=pairs['B'];gt=np.array([r['gt_path'] for r in rows]);perfect=paired_metrics(gt,rows)
    assert perfect['ade_m']==0 and perfect['exit_cross_section_coverage']==1
    assert perfect['paired_exit_gain_mean']==pytest.approx(1.)
    assert perfect['paired_exit_delta_error_m']==pytest.approx(0.)
    assert perfect['valid_response_pairs']==20
    same=np.tile(gt[0:1],(len(rows),1,1));fixed=paired_metrics(same,rows)
    assert fixed['paired_exit_gain_mean']==pytest.approx(0.)
    assert fixed['paired_direction_accuracy']==0
    assert fixed['ade_m']>.1


def test_missing_or_ambiguous_exit_is_not_counted_as_a_success(pairs):
    rows=pairs['B'];short=np.tile(np.c_[np.linspace(0,20,81),np.zeros(81)],(len(rows),1,1))
    m=paired_metrics(short,rows)
    assert m['exit_cross_section_coverage']==0 and m['paired_exit_gain_mean'] is None
    assert m['valid_response_pairs']==0
    section=dict(center=[10.,0.],tangent=[1.,0.])
    assert section_value([[0,0],[20,0],[0,2],[20,4]],section) is None


def test_labels_and_response_metadata_do_not_enter_feature_fingerprint(pairs):
    row=copy.deepcopy(pairs['B'][0]);expected=feature_fingerprint(row)
    row['gt_path']=np.zeros((81,2)).tolist();row['road_response_section']={'arbitrary':'not a feature'}
    row['world_id']='changed';row['prototype_family']='changed'
    assert feature_fingerprint(row)==expected


def test_training_configs_differ_only_in_train_path_and_output_directory():
    a=json.loads((ROOT/'configs/train_urban_road_response_v1_A.json').read_text())
    b=json.loads((ROOT/'configs/train_urban_road_response_v1_B.json').read_text())
    assert {k for k in a if a[k]!=b[k]}=={'train_path','output_dir'}
    assert a['replay']['old_per_batch']==14 and a['replay']['new_per_batch']==2
    assert a['replay']['steps_per_epoch']==30 and a['epochs']==9
    assert a['selection_guard']['max_relative_ade_increase']==.05


def test_review_reads_training_response_separately_and_checks_data_hashes(pairs,tmp_path):
    import hashlib
    from scripts.review_urban_road_response_pilot import load_arm
    rows=pairs['B'];gt=np.asarray([r['gt_path'] for r in rows])
    constant=np.tile(gt[0:1],(len(rows),1,1))
    manifests={}
    for split in ('train','val'):
        path=tmp_path/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        manifests[split]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path/'config.json').write_text(json.dumps({k+'_path':str(tmp_path/(k+'.jsonl')) for k in ('train','val')}))
    (tmp_path/'data_manifest.json').write_text(json.dumps(manifests))
    for phase in ('baseline','best','last'):
        np.savez(tmp_path/(phase+'_predictions.npz'),train=constant,val=gt)
        (tmp_path/(phase+'_metrics.json')).write_text('{}')
    _,_,metrics,_=load_arm(tmp_path)
    assert metrics['last']['paired_exit_gain_mean']==pytest.approx(1.)
    assert metrics['last']['training']['paired_exit_gain_mean']==pytest.approx(0.)
    assert metrics['last']['training']['by_prototype']['test']['paired_exit_gain_mean']==pytest.approx(0.)
    with (tmp_path/'train.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='Data changed after training: train'):
        load_arm(tmp_path)
