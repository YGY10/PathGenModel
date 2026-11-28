"""Restore the current continuation bundle using only Python's standard library.

Verifies all selected parts/archive/members before installing any file. Existing
identical files are skipped, different files fail without overwriting research.
Dataset, checkpoint and config bytes are never relocated or rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST=ROOT/'research_artifacts/continuation_20261128/manifest.json'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def safe_relative(value):
    if not isinstance(value,str) or not value or '\\' in value:
        raise ValueError('Invalid relative archive path')
    p=PurePosixPath(value)
    if not p.parts or p.is_absolute() or any(part in ('.','..') for part in p.parts) or str(p)!=value:
        raise ValueError('Unsafe archive path: '+value)
    return p


def target_path(root,name):
    relative=safe_relative(name);p=root.joinpath(*relative.parts)
    if p.is_symlink() or not p.resolve().is_relative_to(root):
        raise ValueError('Target escapes root: '+name)
    return p


def restore(root,manifest_path,groups=None,verify_only=False,verify_installed=False):
    root=Path(root).resolve();manifest_path=Path(manifest_path).resolve()
    manifest=json.loads(manifest_path.read_text())
    if manifest['version']!=2:raise ValueError('Expected continuation manifest version2')
    requested=set(groups or []);available={g['name'] for g in manifest['groups']}
    if requested-available:raise ValueError('Unknown groups: '+str(requested-available))
    selected=[g for g in manifest['groups'] if not requested or g['name'] in requested]
    expected={}
    for entry in selected:
        for rec in entry['files']:
            safe_relative(rec['path']);target_path(root,rec['path'])
            if rec['path'] in expected:raise ValueError('Duplicate target file')
            expected[rec['path']]=rec
    if not root.is_dir():raise ValueError('Restore root must already be a directory')
    counts=dict(verified=0,installed=0,skipped_identical=0,groups=[g['name'] for g in selected])
    # Stage outside destination paths so late corruption/conflicts never leave a
    # partially restored snapshot. Temporary space is reclaimed on every failure.
    with tempfile.TemporaryDirectory(prefix='pathgen-restore-') as temporary:
        staging=Path(temporary)
        for entry in selected:
            with tempfile.TemporaryFile() as combined:
                digest=hashlib.sha256();total=0
                for part in entry['parts']:
                    safe_relative(part['path'])
                    source=manifest_path.parent/part['path']
                    if source.stat().st_size!=part['bytes'] or sha256(source)!=part['sha256']:
                        raise ValueError('Part checksum mismatch: '+str(source))
                    with source.open('rb') as f:
                        for block in iter(lambda:f.read(1024*1024),b''):
                            combined.write(block);digest.update(block);total+=len(block)
                if total!=entry['archive_bytes'] or digest.hexdigest()!=entry['archive_sha256']:
                    raise ValueError('Archive checksum mismatch: '+entry['name'])
                combined.seek(0);records={r['path']:r for r in entry['files']};seen=set()
                with tarfile.open(fileobj=combined,mode='r:gz') as archive:
                    for member in archive:
                        safe_relative(member.name)
                        if not member.isfile() or member.name not in records or member.name in seen:
                            raise ValueError('Unexpected archive member: '+member.name)
                        rec=records[member.name]
                        if member.size!=rec['bytes']:raise ValueError('Member size mismatch')
                        h=hashlib.sha256();size=0
                        destination=staging.joinpath(*PurePosixPath(member.name).parts)
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        with archive.extractfile(member) as stream, destination.open('xb') as f:
                            for block in iter(lambda:stream.read(1024*1024),b''):
                                h.update(block);size+=len(block);f.write(block)
                        if size!=rec['bytes'] or h.hexdigest()!=rec['sha256']:
                            raise ValueError('Member checksum mismatch: '+member.name)
                        seen.add(member.name);counts['verified']+=1
                if seen!=set(records):raise ValueError('Archive file list mismatch')
            print('Verified archive',entry['name'],len(seen),'files',flush=True)
        if verify_installed:
            for name,rec in expected.items():
                target=target_path(root,name)
                if not target.is_file() or sha256(target)!=rec['sha256']:
                    raise ValueError('Installed file differs or is missing: '+name)
        if not verify_only:
            # Check EVERY existing target before writing ANY output.
            for name,rec in expected.items():
                target=target_path(root,name)
                if target.exists() and (not target.is_file() or sha256(target)!=rec['sha256']):
                    raise FileExistsError('Different existing file: '+str(target)+'; restore into a fresh clone, or move your existing file aside first')
            for name,rec in expected.items():
                target=target_path(root,name)
                if target.exists():counts['skipped_identical']+=1;continue
                target.parent.mkdir(parents=True,exist_ok=True)
                # Atomic install on the destination filesystem, even if /tmp is another disk.
                with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.restore-',delete=False) as f:
                    temporary_target=Path(f.name)
                    try:
                        with (staging/name).open('rb') as inp:shutil.copyfileobj(inp,f)
                    except BaseException:
                        temporary_target.unlink(missing_ok=True);raise
                try:
                    if target.exists():raise FileExistsError('Target appeared during restore: '+str(target))
                    os.link(temporary_target,target)
                    counts['installed']+=1
                finally:temporary_target.unlink(missing_ok=True)
    print(json.dumps(counts,ensure_ascii=False),flush=True)
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    p.add_argument('--group',action='append',dest='groups')
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--verify-installed',action='store_true',help='Also require installed files to match; implies verification only')
    a=p.parse_args();restore(a.root,a.manifest,a.groups,a.verify_only or a.verify_installed,a.verify_installed)
