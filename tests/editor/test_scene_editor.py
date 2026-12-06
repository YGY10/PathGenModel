import json
from pathlib import Path
import numpy as np
import pytest
from scene_editor import export_project, import_project, save_project, curve_points
from infer import prepare_sample, encode_input


def project():
    return {'version':1,'name':'test_scene','navigation':'right','entities':[
        {'id':'guide','kind':'guide','mode':'bezier','points':[[0,1.2],[28,1.2],[57,1.2],[85,1.2]]},
        {'id':'line','kind':'line','mode':'polyline','points':[[0,3],[20,3],[85,3]],
         'confidence':.42,'color':'yellow','line_style':'solid'},
        {'id':'curb','kind':'curb','mode':'bezier','points':[[0,-2],[25,-2],[55,-5],[85,-5]],'confidence':.8}]}


def test_export_preserves_guide_offset_and_matches_actual_encoder():
    row,encoded,summary=export_project(project())
    guide=np.asarray(row['reference_line'])
    np.testing.assert_allclose(guide[:,0],np.arange(81),atol=1e-10)
    np.testing.assert_allclose(guide[:,1],1.2)
    assert row['navigation']=='right' and summary['retained']==2
    reencoded=encode_input(prepare_sample(row),32,32)
    for k in encoded:np.testing.assert_array_equal(encoded[k].numpy(),reencoded[k].numpy())
    attr=encoded['polyline_attr'].numpy()
    line=attr[attr[:,0]>0][0]
    assert line[4]==pytest.approx(.42)
    assert line[5]==1 and line[6]==0 and line[7]==1 and line[8]==0


def test_save_produces_runnable_input_editable_source_and_exact_npz(tmp_path):
    data=save_project(project(),tmp_path)
    row=json.loads(open(data['input_path']).read());source=json.loads(open(data['scene_path']).read())
    assert source==project()
    encoded=encode_input(prepare_sample(row),32,32)
    with np.load(data['encoded_path']) as saved:
        assert set(saved.files)==set(encoded)
        for k in saved.files:np.testing.assert_array_equal(saved[k],encoded[k].numpy())
    from PIL import Image
    with Image.open(data['preview_path']) as image:
        assert image.format=='PNG' and image.width>=1000 and image.height>=800
        assert np.asarray(image.convert('RGB')).std()>10
    assert Path(data['gallery_path']).exists()
    assert Path(data['preview_path']).parent.name in Path(data['gallery_path']).read_text()
    assert '--input ' in data['command'] and data['input_path'] in data['command']


def test_short_guide_fails_before_writing_any_file(tmp_path):
    p=project();p['entities'][0]={'id':'guide','kind':'guide','mode':'polyline','points':[[0,0],[50,0]]}
    with pytest.raises(ValueError,match='至少 80'):save_project(p,tmp_path)
    assert list(tmp_path.iterdir())==[]


def test_guide_is_sampled_by_arc_not_forward_coordinate():
    p=project();p['entities'][0]={'id':'guide','kind':'guide','mode':'polyline','points':[[0,0],[30,40],[90,40]]}
    row,_,_=export_project(p);g=np.asarray(row['reference_line'])
    np.testing.assert_allclose(g[50],[30,40],atol=1e-9)
    np.testing.assert_allclose(g[80],[60,40],atol=1e-9)


def test_smooth_curve_interpolates_endpoints_without_mutating_controls():
    e=project()['entities'][2];saved=json.loads(json.dumps(e));p=curve_points(e)
    assert p[0]==e['points'][0] and p[-1]==e['points'][-1] and e==saved
    assert len(p)>256


def test_import_existing_custom_scene_and_reexport():
    from pathlib import Path
    raw=json.loads((Path(__file__).resolve().parents[2]/'examples/custom_input_split.json').read_text())
    p=import_project(raw);row,_,_=export_project(p)
    assert row['navigation']==raw['navigation']
    assert len(row['reference_line'])==81
    assert len(row['lane_markings'])==len(raw['lane_markings'])
    assert len(row['road_boundaries'])==len(raw['road_boundaries'])
    assert import_project(p)==p


@pytest.mark.parametrize('bad', [float('nan'),-0.1,1.1,True])
def test_invalid_confidence_is_rejected(bad):
    p=project();p['entities'][1]['confidence']=bad
    with pytest.raises(ValueError,match='置信度'):export_project(p)


def test_closed_polygons_are_encoded_as_closed_shapes():
    p=project();p['entities'].append({'id':'stop','kind':'stop','mode':'polygon',
        'points':[[20,-2],[20,2],[20.4,2],[20.4,-2]],'confidence':.9})
    _,encoded,_=export_project(p)
    attr=encoded['polyline_attr'].numpy()
    assert attr[attr[:,2]>0][0,9]==1


def test_duplicate_guides_and_nonfinite_points_are_rejected():
    p=project();p['entities'].append({**p['entities'][0],'id':'second'})
    with pytest.raises(ValueError,match='只能有一条'):export_project(p)
    p=project();p['entities'][0]['points'][0][0]=float('inf')
    with pytest.raises(ValueError,match='有限'):export_project(p)


def test_backfill_adds_only_missing_previews_and_preserves_originals(tmp_path):
    from scene_editor import backfill_previews
    folder=tmp_path/'20260101_120000_000001';folder.mkdir()
    scene=folder/'scene.json';scene.write_text(json.dumps(project()))
    original=scene.read_bytes()
    first=backfill_previews(tmp_path)
    assert first['created']==1 and first['errors']==[]
    assert scene.read_bytes()==original
    png=(folder/'scene.png').read_bytes()
    second=backfill_previews(tmp_path)
    assert second['created']==0 and (folder/'scene.png').read_bytes()==png
    assert 'test_scene' in (tmp_path/'gallery.html').read_text()


def test_gt_is_sampled_as_label_without_changing_any_model_features(tmp_path):
    p=project()
    _,baseline,_=export_project(p)
    p['entities'].append({'id':'gt_1','kind':'gt','mode':'polyline',
                          'points':[[0,0],[30,40],[90,40]]})
    row,encoded,summary=export_project(p)
    np.testing.assert_allclose(row['gt_path'][50],[30,40])
    np.testing.assert_allclose(row['gt_path'][80],[60,40])
    assert summary['gt_points']==81 and summary['supplied']==2
    for key in baseline:
        np.testing.assert_array_equal(baseline[key],encoded[key])
    saved=save_project(p,tmp_path)
    restored=import_project(json.loads(Path(saved['scene_path']).read_text()))
    assert restored==p
    assert json.loads(Path(saved['input_path']).read_text())['gt_path']==row['gt_path']


def test_legacy_gt_import_becomes_editable_without_mutation():
    p=project();p['gt_path']=[[i,0] for i in range(81)]
    original=json.loads(json.dumps(p))
    restored=import_project(p)
    assert p==original and 'gt_path' not in restored
    assert restored['entities'][-1]['kind']=='gt'
    assert export_project(restored)[0]['gt_path']==original['gt_path']


@pytest.mark.parametrize('vertices,message', [([[0,0],[50,0]],'GT 长度'),
                                           ([[0,1],[85,1]],'GT 起点')])
def test_invalid_gt_cannot_write_partial_save(tmp_path,vertices,message):
    p=project();p['entities'].append({'id':'gt','kind':'gt','mode':'polyline','points':vertices})
    with pytest.raises(ValueError,match=message):save_project(p,tmp_path)
    assert not list(tmp_path.iterdir())


def test_duplicate_gt_is_rejected():
    p=project()
    for name in ('gt_a','gt_b'):
        p['entities'].append({'id':name,'kind':'gt','mode':'polyline','points':[[0,0],[85,0]]})
    with pytest.raises(ValueError,match='只能有一条 GT'):export_project(p)


def test_gt_centering_archive_is_saved_but_does_not_enter_model_input(tmp_path):
    p=project();p['entities'].append({'id':'gt','kind':'gt','mode':'polyline',
        'points':[[0,0],[85,0]],'original_handdrawn':{'mode':'polyline','points':[[0,0],[85,.7]]},
        'centering_history':[{'left':'line','right':'curb','start':20,'end':70,'blend':5}]})
    saved=save_project(p,tmp_path)
    source=import_project(json.loads(Path(saved['scene_path']).read_text()))
    assert source['entities'][-1]['original_handdrawn']==p['entities'][-1]['original_handdrawn']
    row=json.loads(Path(saved['input_path']).read_text())
    assert 'original_handdrawn' not in row and 'centering_history' not in row


def test_guide_semantics_export_clips_and_roundtrips_without_changing_features(tmp_path):
    p=project()
    _,baseline,_=export_project(p)
    segments=[{'start_s':0,'end_s':20,'lane_type':'normal','in_junction':False},
              {'start_s':20,'end_s':82,'lane_type':'split','in_junction':True},
              {'start_s':82,'end_s':85,'lane_type':'normal','in_junction':False}]
    p['entities'][0]['guide_segments']=segments
    row,encoded,_=export_project(p)
    assert row['guide_segments']==[segments[0],{**segments[1],'end_s':80}]
    for key in baseline:np.testing.assert_array_equal(baseline[key],encoded[key])
    saved=save_project(p,tmp_path)
    source=import_project(json.loads(Path(saved['scene_path']).read_text()))
    assert source['entities'][0]['guide_segments']==segments
    restored=import_project(row)
    assert restored['entities'][0]['guide_segments']==row['guide_segments']
    assert export_project(restored)[0]['guide_segments']==row['guide_segments']


def test_guide_semantics_default_and_length_changes():
    from scene_editor import guide_segments
    assert guide_segments(None,90)==[{'start_s':0.,'end_s':90,'lane_type':'normal','in_junction':False}]
    segments=[{'start_s':0,'end_s':20,'lane_type':'normal','in_junction':False},
              {'start_s':20,'end_s':60,'lane_type':'split','in_junction':True}]
    assert guide_segments(segments,90)[-1]['end_s']==90
    assert guide_segments(segments,10)==[{**segments[0],'end_s':10}]
    assert guide_segments(segments,20)==[segments[0]]
    assert segments[-1]['end_s']==60


@pytest.mark.parametrize('changes',[
    {'start_s':1},{'end_s':0},{'end_s':float('nan')},
    {'end_s':True},{'lane_type':'other'},{'in_junction':'false'}])
def test_invalid_guide_semantics_rejected_on_import_and_export(changes):
    p=project();p['entities'][0]['guide_segments']=[{
        'start_s':0,'end_s':85,'lane_type':'normal','in_junction':False,**changes}]
    with pytest.raises(ValueError,match='Guide 语义'):export_project(p)
    with pytest.raises(ValueError,match='Guide 语义'):import_project(p)


def test_guide_semantics_gaps_and_overlaps_rejected():
    from scene_editor import guide_segments
    for start in (19,21):
        with pytest.raises(ValueError,match='连续'):
            guide_segments([{'start_s':0,'end_s':20,'lane_type':'normal','in_junction':False},
                            {'start_s':start,'end_s':80,'lane_type':'split','in_junction':True}],80)
