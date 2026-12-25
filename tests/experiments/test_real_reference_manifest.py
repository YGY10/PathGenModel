import json
from pathlib import Path
import pytest
from scripts.build_urban_road_pairs import sha
from scripts.train_real_reference_pilot import load_real

def test_explicit_logged_reference_manifest(tmp_path):
    old=tmp_path/'older.jsonl';old.write_text('')
    root=tmp_path/'replay';root.mkdir()
    cfg={'real_replay_root':str(root),'older_vetted':str(old),
         'older_train_clips':[],'older_recording':'old',
         'recording_split':{'train':['new'],'val':[],'test':[]}}
    assert load_real(cfg)=={'train':[],'val':[],'test':[]}
    row={'source_recording':'new','event_id':'event','bev_stamp':1,
         'nlopt_ok':True,'nlopt_source':'same_cycle_ssm_log_verified',
         'teacher_validation':{'scheme':'logged_v3_raw_geometry_v1'},'target_mask':[True]*78+[False]*3}
    f=tmp_path/'new.jsonl';f.write_text(json.dumps(row)+'\n')
    mf=tmp_path/'manifest.json'
    entry={'recording':'new','event':'event','file':str(f),'sha256':sha(f)}
    manifest={'schema':'logged-real-reference-v1','splits':{'train':entry}}
    mf.write_text(json.dumps(manifest))
    cfg['additional_real_manifests']=[str(mf)]
    assert load_real(cfg)['train']==[row]
    # The exact same manifest also works after moving the archive to another PC.
    entry['file']=str(tmp_path/'old_machine'/'new.jsonl')
    mf.write_text(json.dumps(manifest))
    assert load_real(cfg)['train']==[row]
    cfg['recording_split']={'train':[],'val':['new'],'test':[]}
    with pytest.raises(ValueError,match='split mismatch'):load_real(cfg)
    cfg['recording_split']={'train':['new'],'val':[],'test':[]}
    f.write_text(json.dumps(row)+'\n\n')
    with pytest.raises(ValueError,match='hash mismatch'):load_real(cfg)
