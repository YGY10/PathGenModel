"""Source contracts and semantic conversion must not alter physical geometry."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from Dataset.dataset import encode_sample
from Dataset.input import encode_input, inspect_input, prepare_sample
from Dataset.matrix_lite import normalize_sample
from scripts.prepare_real_input import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def profile():
    return json.loads((ROOT/'configs/matrix_lite_input_v1.json').read_text())


@pytest.fixture
def raw():
    path = [[float(i), 0.] for i in range(81)]
    return dict(schema='matrix-lite/pathgen-sample-v1',
                coordinate_system=dict(name='anchor_ego',x='forward',y='left',unit='m'),
                navigation='straight',reference_line=path,gt_path=deepcopy(path),
                source_geometry={'untransformed': [[100,200]]},manual_review='pending',training_eligible=True,
                lane_markings=[dict(id='line',source_id='line',points=[[-5.,2.],[20.,2.]],
                                    raw_color=2,raw_marking=16,raw_confidence=.8)],
                road_boundaries=[],crosswalks=[],
                stop_lines=[dict(id='stop',points=[[5,-1],[5,1],[6,1],[6,-1]],raw_confidence=1,confidence=1)])


def test_mapping_preserves_geometry_and_raw_input(raw, profile):
    before = deepcopy(raw)
    row, audit = normalize_sample(raw, profile)
    assert raw == before
    assert row['lane_markings'][0]['color'] == 'white'
    assert row['lane_markings'][0]['line_style'] == 'solid'
    assert row['lane_markings'][0]['raw_marking'] == 16
    assert row['stop_lines'][0]['confidence'] == .01  # raw integer1 is not normalized1
    assert 'source_geometry' not in row
    assert row['reference_line'] == raw['reference_line']
    assert row['gt_path'] == raw['gt_path']
    for field in ('lane_markings','stop_lines'):
        assert [obj['points'] for obj in row[field]] == [obj['points'] for obj in raw[field]]
    assert audit['source_manual_review'] == 'pending'
    assert audit['training_admission'] == 'not_evaluated'
    assert audit['coarse_attributes'][0]['raw'] == 16
    old = encode_input(prepare_sample(raw),32,32)
    new = encode_input(row,32,32)
    for key in old:
        if key != 'polyline_attr':
            assert np.array_equal(old[key],new[key])
    assert set(new) == {'bev_points','point_mask','polyline_mask','polyline_attr','guide','navigation'}
    # Provided odometry GT cannot enter model features.
    row['gt_path'] = [[float(i), 9.] for i in range(81)]
    for key,value in encode_input(row,32,32).items():
        assert np.array_equal(value,new[key])
    row.pop('gt_path')
    for key,value in encode_input(row,32,32).items():
        assert np.array_equal(value,new[key])


@pytest.mark.parametrize('code', [64,128,512,999999,0])
def test_unknown_markings_stay_unknown(raw, profile, code):
    raw['lane_markings'][0].update(raw_marking=code, line_style='solid')
    row,audit = normalize_sample(raw,profile)
    assert row['lane_markings'][0]['line_style'] == 'unknown'
    assert audit['unknown_attributes']


@pytest.mark.parametrize('change,match', [
    (lambda r:r.update(navigation=None),'unconfirmed'),
    (lambda r:r.update(reference_line=[]),'guide'),
    (lambda r:r['coordinate_system'].update(y='right'),'anchor_ego'),
    (lambda r:r.update(schema='other'),'schema'),
    (lambda r:r['lane_markings'][0].update(raw_confidence=80),'raw_confidence'),
    (lambda r:r['stop_lines'][0].update(raw_confidence=.5),'integer'),
    (lambda r:r['stop_lines'][0].update(raw_confidence=101),'raw_confidence'),
    (lambda r:r['stop_lines'][0].update(raw_confidence=float('nan')),'raw_confidence'),
    (lambda r:r['lane_markings'][0].update(raw_color=2.5),'integer'),
    (lambda r:r['lane_markings'][0].update(points=[[0,float('inf')],[1,2]]),'points'),
    (lambda r:r.update(gt_path=[[0,0]]),'gt_path'),
])
def test_rejections(raw, profile, change, match):
    change(raw)
    with pytest.raises(ValueError,match=match):
        normalize_sample(raw,profile)


def test_fallback_and_explicit_nav(raw,profile):
    raw['navigation']=None
    raw['stop_lines'][0].pop('raw_confidence')
    raw['stop_lines'][0].pop('confidence')
    row,audit=normalize_sample(raw,profile,navigation='right')
    assert row['navigation']=='right' and raw['navigation'] is None
    assert row['stop_lines'][0]['confidence']==1
    assert audit['confidence_fallback_objects']==['stop_lines[0]']
    assert audit['navigation_source']=='explicit_override'


def test_capacity_matches_training_and_reports_drops(raw,profile):
    raw['lane_markings'] += [dict(id='near',source_id='near',points=[[0,1],[5,1]])]
    row,_=normalize_sample(raw,profile)
    report,encoded=inspect_input(row,max_lines=2,max_points=16)
    training=encode_sample(row,max_lines=2,max_points=16)
    assert report['retained'][0]['id']=='stop'  # training reserves boxes first
    assert report['retained'][1]['id']=='near'
    assert [item['id'] for item in report['dropped']]==['line']
    for key,value in encoded.items():
        assert np.array_equal(value,training[key])


def test_cli_batch_reports_invalid_and_saves_exact_features(tmp_path,raw):
    src=tmp_path/'source';src.mkdir()
    for name in ('good','bad'):
        p=src/name;p.mkdir()
        r=deepcopy(raw)
        if name=='bad':r['navigation']=None
        (p/'sample.json').write_text(json.dumps(r))
    original=(src/'good/sample.json').read_bytes()
    output=tmp_path/'out'
    assert main(['--input',str(src),'--output-dir',str(output)])==0
    manifest=json.loads((output/'manifest.json').read_text())
    assert (manifest['ready'],manifest['rejected'])==(1,1)
    assert not (output/'bad/input.json').exists()
    report=json.loads((output/'good/report.json').read_text())
    assert report['source_sha256']==hashlib.sha256(original).hexdigest()
    assert (src/'good/sample.json').read_bytes()==original
    row=prepare_sample(json.loads((output/'good/input.json').read_text()))
    expected=encode_input(row,32,32)
    with np.load(output/'good/model_input.npz',allow_pickle=False) as tensors:
        assert set(tensors.files)==set(expected)
        for key,value in expected.items():
            assert np.array_equal(tensors[key],value)
    with pytest.raises(SystemExit):
        main(['--input',str(src),'--output-dir',str(output)])


def test_cli_single_rejected_no_input_and_no_batch_nav_guess(tmp_path,raw):
    src=tmp_path/'sample.json';raw['reference_line']=[]
    src.write_text(json.dumps(raw))
    output=tmp_path/'out'
    assert main(['--input',str(src),'--output-dir',str(output)])==1
    assert (output/'report.json').exists() and not (output/'input.json').exists()
    with pytest.raises(SystemExit):
        main(['--input',str(tmp_path),'--output-dir',str(tmp_path/'other'),'--navigation','straight'])


@pytest.mark.parametrize('field,raw_score,expected', [
    ('lane_markings', 0, 0), ('lane_markings', 1, 1),
    ('stop_lines', 0, 0), ('stop_lines', 1, .01), ('stop_lines', 100, 1),
])
def test_confidence_uses_source_contract_at_endpoints(raw,profile,field,raw_score,expected):
    raw[field][0]['raw_confidence']=raw_score
    row,_=normalize_sample(raw,profile)
    assert row[field][0]['confidence']==expected


def test_profile_cannot_emit_unsupported_model_attribute(raw,profile):
    profile['colors']['2']['target']='blue'
    with pytest.raises(ValueError,match='mapping'):
        normalize_sample(raw,profile)
