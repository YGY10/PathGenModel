"""Prepare matched A/B replay pilots from the three approved urban previews.

Only data encoding and configuration preparation; never model training/inference.
A deliberately repeats fixed-road rows to match B's Guide exposure, not to
pretend those repetitions are independent roads.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infer import encode_input, prepare_sample
from scene_editor import curve_points
from scripts.build_handdrawn_multiguide import deform, PROFILES
from scripts.build_urban_road_response_preview import (
    FIELDS, frame, road_variant, validate,
)
from scripts.build_prototype_families import at, write


def guide_variants(raw, dense):
    values = [('original', 0., raw['reference_line'])]
    for profile in PROFILES:
        amplitudes = (-.3, -.15, .15, .3) if profile == 'plateau' else (-.3, -.15, -.075, .15, .3)
        for a in amplitudes:
            p, _ = deform(dense, profile, a)
            values.append((profile, a, p.tolist()))
    assert len(values) == 20
    assert len({json.dumps(v[2]) for v in values}) == 20
    return values


def paired_rows(raw, dense, prototype):
    spec = frame(dense['gt'])
    center = at(dense['gt'], [65.])[0]
    tangent = np.diff(at(dense['gt'], [64., 66.]), axis=0)[0]
    tangent /= np.linalg.norm(tangent)
    response = dict(center=center.tolist(), tangent=tangent.tolist())
    result = {'A': [], 'B': []}
    for slot, amount in enumerate((0., -1., 1.)):
        transformed = road_variant(raw, dense['gt'], amount, spec)
        for variant, (profile, amplitude, guide) in enumerate(guide_variants(raw, dense['guide']), 1):
            for arm, road, actual in [('A', raw, 0.), ('B', transformed, amount)]:
                r = copy.deepcopy(road)
                r.update(id=f'urban_{arm}_p{prototype}_s{slot}_g{variant:02d}',
                         world_id=f'urban_response_source_{prototype}', prototype_id=prototype,
                         prototype_family=f'urban_response_source_{prototype}', pose_distance_m=0.,
                         guide_variant=variant, reference_line=copy.deepcopy(guide),
                         road_shift_m=actual, matched_road_slot_m=amount,
                         guide_profile=profile, guide_amplitude_m=amplitude,
                         road_response_section=response, gt_valid_mask=[True]*81)
                validate(r, raw, dense['gt'], actual, spec)
                result[arm].append(r)
    for a, b in zip(result['A'], result['B']):
        assert a['reference_line'] == b['reference_line']
        assert a['navigation'] == b['navigation']
        assert a['guide_variant'] == b['guide_variant']
    return result


def feature_fingerprint(row):
    # IDs and labels are deliberately excluded; report actual unique model input.
    e = encode_input(prepare_sample(row), 32, 32)
    h = hashlib.sha256()
    for k in sorted(e):
        h.update(k.encode()); h.update(e[k].numpy().tobytes())
    return h.hexdigest()


def config(arm, output, prefix):
    base = json.loads((ROOT/'configs/train_handdrawn_replay_half_lr_v1.json').read_text())
    base.update(train_path=str(output/f'A_train.jsonl' if arm == 'A' else output/'B_train.jsonl'),
                val_path=str(output/'val.jsonl'),
                output_dir=f'outputs/training_{prefix}_{arm}',
                evaluation_groups={}, empty_bev_groups=['train','val'])
    return base


def build(preview, output, prefix):
    config_paths = {a: ROOT/'configs'/f'train_{prefix}_{a}.json' for a in ('A','B')}
    for arm,path in config_paths.items():
        if path.exists() and json.loads(path.read_text()) != config(arm,output,prefix):
            raise ValueError('Different config exists; use a new config prefix')
    original_manifest = json.loads((preview/'manifest.json').read_text())
    if original_manifest['candidate_count'] != 27:
        raise ValueError('Expected the reviewed 27-case preview')
    output.mkdir(parents=True, exist_ok=False)
    train = {'A': [], 'B': []}; val = []; sources = []
    for case in original_manifest['cases']:
        source = Path(case['source'])
        if not source.exists():
            source = ROOT/'outputs/scene_editor'/source.name
        for f, expected in case['source_sha256'].items():
            assert hashlib.sha256((source/f).read_bytes()).hexdigest() == expected, 'Source changed after review'
        raw = json.loads((source/'input.json').read_text())
        scene = json.loads((source/'scene.json').read_text())
        dense = {e['kind']: np.asarray(curve_points(e)) for e in scene['entities'] if e['kind'] in ('gt','guide')}
        rows = paired_rows(raw, dense, case['source_prototype'])
        if case['source_prototype'] == '07':
            val.extend(rows['B'])
        else:
            for arm in train:
                train[arm].extend(rows[arm])
        sources.append(dict(prototype=case['source_prototype'], source=str(source), hashes=case['source_sha256']))
    assert len(train['A']) == len(train['B']) == 120 and len(val) == 60
    families = lambda rows: {r['prototype_family'] for r in rows}
    assert not families(train['B']) & families(val)
    # All interventions of a source remain together; no same-road random split.
    for name, rows in [('A_train',train['A']),('B_train',train['B']),('val',val)]:
        (output/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
    distinct = {name:len({feature_fingerprint(r) for r in rows}) for name,rows in
                [('A_train',train['A']),('B_train',train['B']),('val',val)]}
    assert distinct == {'A_train':40,'B_train':120,'val':60}
    for arm, path in config_paths.items():
        if not path.exists():
            write(path, config(arm, output, prefix))
    info = dict(status='pilot_prepared_training_not_started', approval=dict(date='2026-11-25',
                user_statement='我觉得合理', scope='27 previews in '+str(preview),
                extension='20 Guide variants within +/-0.3m using previously reviewed profile families; not 180 independent roads'),
                rows=dict(A_train=120,B_train=120,val=60), unique_model_inputs=distinct,
                train_prototypes=['02','04'], development_val_prototypes=['07'],
                configs={a:str(p.relative_to(ROOT)) for a,p in config_paths.items()},
                sources=sources, road_shifts_m=[0,-1,1], guide_variant_count=20,
                matched_control='Identical Guide marginal/exposure, row counts, seed, replay schedule, initialization and optimization; A repeats each fixed-road input three times.',
                limitations=['Only three source prototypes; right-turn07 repeatedly used for development, not independent generalization test.',
                             'Only open observed spans and rigid boxes deformed; no recovered physical drivable area.',
                             'No new pose, sensor noise, road topology or vehicle safety guarantees.',
                             'A has40 unique training inputs vs B120; duplicate A rows match exposure, not independent data.',
                             'Legacy comparison.png shows a zero-road-shift example; paired road-response review is required.'])
    write(output/'manifest.json',info)
    print(json.dumps(info,ensure_ascii=False,indent=2))
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',type=Path,default=ROOT/'outputs/urban_road_response_preview/20261125_v1')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--config-prefix',default='urban_road_response_v1')
    args=parser.parse_args()
    torch.set_num_threads(1)
    build(args.preview,args.output_dir,args.config_prefix)
