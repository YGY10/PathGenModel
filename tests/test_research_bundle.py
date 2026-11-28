import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from scripts.package_research_bundle import package_group
from scripts.restore_research_bundle import restore, safe_relative


def bundle(tmp_path):
    source=tmp_path/'source';source.mkdir()
    files=[]
    for name,data in [('outputs/data/train.jsonl',b'{"id":"one"}\n'),('outputs/model/best.pt',bytes(range(256)))]:
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);files.append(path)
    out=tmp_path/'artifacts';out.mkdir()
    group=package_group(source,out,'core',files,part_size=53)
    manifest=out/'manifest.json';manifest.write_text(json.dumps(dict(version=2,groups=[group])))
    target=tmp_path/'target';target.mkdir()
    return source,out,manifest,target,group


def test_roundtrip_exact_bytes_and_idempotent_restore(tmp_path):
    source,_,manifest,target,group=bundle(tmp_path)
    result=restore(target,manifest)
    assert result['installed']==2
    for rec in group['files']:assert (target/rec['path']).read_bytes()==(source/rec['path']).read_bytes()
    again=restore(target,manifest)
    assert again['installed']==0 and again['skipped_identical']==2
    assert restore(target,manifest,verify_only=True,verify_installed=True)['verified']==2


def test_part_corruption_does_not_install_any_file(tmp_path):
    _,out,manifest,target,group=bundle(tmp_path)
    part=out/group['parts'][-1]['path'];data=bytearray(part.read_bytes());data[0]^=1;part.write_bytes(data)
    with pytest.raises(ValueError,match='Part checksum mismatch'):restore(target,manifest)
    assert list(target.iterdir())==[]


def test_conflict_is_found_before_installing_other_files(tmp_path):
    _,_,manifest,target,group=bundle(tmp_path)
    conflict=target/group['files'][-1]['path'];conflict.parent.mkdir(parents=True);conflict.write_bytes(b'other research')
    with pytest.raises(FileExistsError,match='Different existing file'):restore(target,manifest)
    assert conflict.read_bytes()==b'other research'
    assert not (target/group['files'][0]['path']).exists()


def test_installed_file_verification_detects_local_changes(tmp_path):
    _,_,manifest,target,group=bundle(tmp_path);restore(target,manifest)
    (target/group['files'][0]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Installed file differs'):restore(target,manifest,verify_only=True,verify_installed=True)


@pytest.mark.parametrize('path',['../escape','/absolute','outputs/../escape','a//b','a\\b','.',''])
def test_unsafe_paths_rejected(path):
    with pytest.raises(ValueError):safe_relative(path)


def test_symlink_archive_member_is_rejected_without_writes(tmp_path):
    out=tmp_path/'artifacts';out.mkdir();target=tmp_path/'root';target.mkdir()
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
        item=tarfile.TarInfo('outputs/link');item.type=tarfile.SYMTYPE;item.linkname='/tmp/elsewhere';tar.addfile(item)
    data=buffer.getvalue();(out/'core.part000').write_bytes(data);digest=hashlib.sha256(data).hexdigest()
    group=dict(name='core',archive_sha256=digest,archive_bytes=len(data),
               parts=[dict(path='core.part000',bytes=len(data),sha256=digest)],
               files=[dict(path='outputs/link',bytes=0,sha256=hashlib.sha256(b'').hexdigest())])
    manifest=out/'manifest.json';manifest.write_text(json.dumps(dict(version=2,groups=[group])))
    with pytest.raises(ValueError,match='Unexpected archive member'):restore(target,manifest)
    assert list(target.iterdir())==[]


def test_unknown_group_rejected_before_any_write(tmp_path):
    _,_,manifest,target,_=bundle(tmp_path)
    with pytest.raises(ValueError,match='Unknown groups'):restore(target,manifest,groups=['missing'])
    assert list(target.iterdir())==[]
