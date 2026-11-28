"""Publish an allowlisted continuation snapshot as checksum-verified 8MiB parts.

Standard library only. Refuses to overwrite an existing bundle. Does not delete
source outputs, alter checkpoints, run inference, or include machine credentials.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-11-28'
PART_SIZE = 8*1024*1024


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def collect(root, name, checkpoints=None):
    p=root/name
    if not p.exists():raise FileNotFoundError(p)
    candidates=[p] if p.is_file() else sorted(p.rglob('*'))
    files=[]
    for f in candidates:
        if not f.is_file():continue
        if f.is_symlink() or not f.resolve().is_relative_to(root.resolve()):
            raise ValueError('Symlink or outside path: '+str(f))
        relative=f.relative_to(root)
        if any(part.startswith('.') for part in relative.parts):continue
        if f.suffix=='.pt' and checkpoints is not None and f.name not in checkpoints:continue
        files.append(f)
    return files


def package_group(root, destination, name, files, part_size=PART_SIZE):
    root=Path(root).resolve();destination=Path(destination)
    if part_size<1:raise ValueError('Positive part size required')
    records=[]
    with tempfile.TemporaryFile() as archive:
        with gzip.GzipFile(fileobj=archive,mode='wb',compresslevel=6,mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w|',format=tarfile.PAX_FORMAT) as tar:
                for path in sorted(set(map(Path,files))):
                    if path.is_symlink():raise ValueError('No symlinks')
                    rel=path.resolve().relative_to(root).as_posix()
                    before=path.stat();digest=sha256(path)
                    info=tar.gettarinfo(str(path),arcname=rel)
                    info.uid=info.gid=info.mtime=0;info.uname=info.gname='';info.mode=0o644
                    with path.open('rb') as stream:tar.addfile(info,stream)
                    after=path.stat()
                    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                        raise RuntimeError('Source changed during packaging: '+rel)
                    records.append(dict(path=rel,bytes=before.st_size,sha256=digest))
        archive.seek(0);h=hashlib.sha256();parts=[];total=0
        for index,chunk in enumerate(iter(lambda:archive.read(part_size),b'')):
            path=destination/f'{name}.part{index:03d}'
            with path.open('xb') as f:f.write(chunk)
            h.update(chunk);total+=len(chunk)
            parts.append(dict(path=path.name,bytes=len(chunk),sha256=hashlib.sha256(chunk).hexdigest()))
    return dict(name=name,archive_sha256=h.hexdigest(),archive_bytes=total,
                unpacked_bytes=sum(r['bytes'] for r in records),parts=parts,files=records)


def build(root, destination):
    root=Path(root).resolve();destination=Path(destination)
    core=[]
    for name,pts in [
        ('outputs/training_road_mixed_guide_aug_v1',{'best.pt'}),
        ('outputs/training_handdrawn_replay_half_lr_v1',{'best.pt','epoch_001.pt'}),
        ('outputs/training_urban_road_response_v1_A',{'best.pt','last.pt','epoch_001.pt'}),
        ('outputs/training_urban_road_response_v1_B',{'best.pt','last.pt','epoch_001.pt'}),
        ('outputs/urban_road_response_pilot/20261125_v1',None),
        ('outputs/urban_road_response_preview/20261125_v1',None),
        ('outputs/handdrawn_zero_pose_control/20261112_v1/audit',None),
        ('outputs/handdrawn_pose_pilot/20261112_v1/audit/val.jsonl',None),
        ('outputs/custom_case_review/20261116_left_v2',None),
        ('outputs/custom_inference/20261116_165911_535854',None),
    ]:core.extend(collect(root,name,pts))
    groups=dict(core=core,
                replay_data=collect(root,'outputs/road_mixed_v2/audit'),
                geometry_control=collect(root,'outputs/road_conditioning/20261117_v2'))
    allfiles=[p for files in groups.values() for p in files]
    if len(allfiles)!=len(set(allfiles)):raise ValueError('Duplicate files across groups')
    destination.mkdir(parents=True,exist_ok=False)
    archives=[]
    for name,paths in groups.items():
        print('Packaging',name,len(paths),'files',round(sum(p.stat().st_size for p in paths)/2**20,2),'MiB raw',flush=True)
        entry=package_group(root,destination,name,paths);archives.append(entry)
        print('Packed',name,round(entry['archive_bytes']/2**20,2),'MiB,',len(entry['parts']),'parts',flush=True)
    versions={}
    for name in ('torch','numpy','matplotlib','shapely','pytest','tensorboard'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    manifest=dict(version=2,snapshot_date=DATE,source_commit_before_bundle_commit=commit,
        python=platform.python_version(),packages=versions,groups=archives,
        model_policy=dict(formal_baseline='outputs/training_road_mixed_guide_aug_v1/best.pt',
            expected_baseline_sha256='ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e',
            half_lr_candidates=['outputs/training_handdrawn_replay_half_lr_v1/epoch_001.pt','outputs/training_handdrawn_replay_half_lr_v1/best.pt'],
            urban_ab='best.pt is epoch0; last/epoch001 are diagnostic failed fine-tunes, not replacements.',
            geometry_control='Four best.pt files fit only the clean two-boundary task, not urban deployment.'),
        omitted=['Older incomplete experiments and redundant checkpoint snapshots.',
                 'Per-run epoch_009.pt when last.pt has the same epoch/model; fixed-epoch prediction arrays are retained.',
                 'Original mixed last.pt, half-LR last/epoch009 (less useful than selected candidates).',
                 'Historical Oracle snapshot already published separately in research_artifacts/manifest.json.',
                 'Remote independent urban_road_pairs full dataset not present here; retain its code and small reports, regenerate if needed.',
                 'Python caches, environments, dotfiles, credentials and machine configuration.'],
        restore_contract='Paths and bytes remain exact; no dataset/checkpoint/config provenance rewriting. Identical installed files are skipped, differing files are never overwritten.')
    baseline=next(r for e in archives for r in e['files'] if r['path']==manifest['model_policy']['formal_baseline'])
    if baseline['sha256']!=manifest['model_policy']['expected_baseline_sha256']:
        raise ValueError('Wrong mixed baseline checkpoint version')
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Bundle complete:',destination,'compressed MiB',round(sum(e['archive_bytes'] for e in archives)/2**20,2),flush=True)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output-dir',type=Path,default=ROOT/'research_artifacts/continuation_20261128')
    a=p.parse_args();build(a.root,a.output_dir)
