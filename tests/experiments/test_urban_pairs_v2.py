"""V2 sampling, physical frames, observation isolation and preflight."""
import copy
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import urban_pairs_v2 as v2
from scripts.build_urban_road_pairs import base_family, make_family, validate, sha
from scripts.train_urban_road_pairs import paired_metrics, preflight
from scripts.urban_response import road_pairs

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / 'configs/urban_road_pairs_v2.json').read_text())


def family(kind, seed, layout, split='train'):
    return make_family(kind, seed, 'sample', CFG['road_amplitudes_m'][split],
                       v2.guide_offsets(CFG), CFG['qualities'], version=2, layout=layout)


@pytest.fixture(scope='module')
def addition():
    return family('addition_right', 311212, v2.LAYOUTS[0])


def test_layout_independent_of_seed_and_road_retry():
    for layout in v2.LAYOUTS:
        for seed in (261212, 261213):
            f = base_family('addition_right', seed, layout=layout)
            p = f['parameters']
            assert (p['entry_lanes'], p['exit_lanes'], p['change_side']) == layout
            x = np.interp([s for _, s in f['poses']], v2.arclength(f['route']), f['route'][:, 0])
            np.testing.assert_allclose(x, [-10, 0, p['length_m']/2, p['length_m']+5], atol=.001)
    with pytest.raises(ValueError, match='explicit layout'):
        family('addition_left', 261212, None)


def test_addition_poses_and_guide_factorial(addition):
    rows, _, labels, worlds = addition
    assert validate(rows, labels)['samples'] == 96
    assert len(worlds) == 6 and len(road_pairs(rows)) == 48
    assert {r['metadata']['pose_name'] for r in rows} == set(v2.ADDITION_POSES)
    for i, j in road_pairs(rows):
        a, b = rows[i], rows[j]
        m = a['metadata']
        assert m['observation_seed'] == b['metadata']['observation_seed']
        w = worlds[a['world_id']]
        if m['pose_name'] in ('during_mid', 'after_5'):
            assert w['shear']['start_m'] > w['parameters']['length_m'] / 2
        assert abs(a['gt_path'][-1][1] - b['gt_path'][-1][1]) > 1.4
        np.testing.assert_allclose(a['gt_path'][0], [0, 0], atol=1e-7)
    early = [r for r in rows if r['metadata']['pose_name']=='approach_10'
             and r['metadata']['quality']=='clean']
    actual = {(round(r['reference_line'][0][1], 3),
               round(r['reference_line'][-1][1] - r['gt_path'][-1][1] + r['metadata']['road_amplitude_m'], 3),
               r['metadata']['road_amplitude_m']) for r in early}
    assert actual == set(product(CFG['guide_start_biases_m'], CFG['guide_end_biases_m'], [-.8, .8]))
    metrics = paired_metrics([r['gt_path'] for r in rows], rows, labels)
    assert metrics['road_response_gain'] == pytest.approx(1.)
    assert metrics['by_layout']['2->3_left']['ade_valid_m'] == 0.
    assert metrics['by_layout']['2->3_left']['road_response_gain'] == pytest.approx(1.)
    assert metrics['by_pose']['after_5']['complete_road_groups'] == 12
    assert metrics['by_quality']['hard']['complete_road_groups'] == 16
    assert paired_metrics([r['reference_line'] for r in rows], rows, labels)['road_response_gain'] == 0.


def test_perception_levels_and_seed_replay(addition):
    rows, _, labels, _ = addition
    for r in rows:
        m = r['metadata']
        assert m['vcs_fov_m']['forward'] == dict(clean=85, medium=65, hard=45)[m['quality']]
        assert r['lane_markings'] or r['road_boundaries']
    events = [label['perception_events'] for label in labels.values()]
    assert all(not e['clean'] for e in events)
    assert {item['event'] for e in events for item in e['hard']} == {'gap', 'missing'}
    points = np.c_[np.arange(-30, 100), np.zeros(130)]
    elements = [dict(type='curb', id='a', points=points)]
    def obs(profile, seed=42):
        return v2.observe(elements, np.zeros(2), np.array([1., 0.]), profile, seed, False)
    assert obs('hard', 3)[1] == [dict(source_id='a', event='missing')]
    assert obs('hard') == obs('hard')
    for quality in ['clean', 'medium', 'hard']:
        edges = obs(quality)[0]['road_boundaries']
        assert edges and bool(np.any(np.array(edges[0]['points'])[:,1])) == (quality != 'clean')


def test_junction_and_three_shift_evaluation():
    rows, _, truth, _ = family('junction_right', 281212, None, 'test')
    assert validate(rows, truth)['samples'] == 72
    assert paired_metrics([r['gt_path'] for r in rows], rows, truth)['complete_road_groups'] == 24


def grid(split):
    for kind in CFG['kinds']:
        addition = kind.startswith('addition')
        poses = v2.ADDITION_POSES if addition else ('approach_10', 'entry')
        for i in range(CFG['families_per_kind'][split]):
            name = f'{split}_{kind}_{i}'
            layout = v2.layout_name(v2.LAYOUTS[i % 6]) if addition else 'junction'
            for j, (pose, q, amp, (a, b)) in enumerate(product(
                    poses, CFG['qualities'], CFG['road_amplitudes_m'][split], v2.guide_offsets(CFG))):
                yield dict(id=f'{name}_{j}', family_id=name, prototype_family=name,
                           metadata=dict(kind=kind, layout=layout, pose_name=pose, quality=q,
                                         road_amplitude_m=amp, guide_start_bias_m=a, guide_end_bias_m=b))


def test_coverage_refuses_layout_collapse_and_missing_cell():
    v2.validate_config(CFG)
    for split in ('train', 'val', 'test'):
        rows = list(grid(split))
        report = v2.coverage(rows, CFG, split)
        assert len(report) == 3 and all(len(sides) == 6 for sides in report.values())
        with pytest.raises(ValueError, match='incomplete'):
            v2.coverage(rows[:-1], CFG, split)
        for r in rows:
            r['metadata']['layout'] = '2->4_left'
        with pytest.raises(ValueError, match='unbalanced'):
            v2.coverage(rows, CFG, split)
    bad = copy.deepcopy(CFG)
    bad['families_per_kind']['train'] = 4
    with pytest.raises(ValueError, match='multiple'):
        v2.validate_config(bad)


def test_preflight_rejects_changed_truth_and_config(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = json.loads((ROOT/'configs/train_urban_response_v2.json').read_text())
    assert cfg['architecture'] == 'v1' and cfg['response_weight'] == .1
    assert cfg['replay']['old_per_batch'] == 12 and cfg['fixed_lr']
    stub = tmp_path / 'stub'
    stub.write_text('stub')
    cfg.update(data_dir=str(tmp_path), init_checkpoint=str(stub), expected_init_sha256=sha(stub),
               old_val_path=str(stub))
    cfg['replay']['path'] = str(stub)
    del cfg['response_weight']  # metadata-only fixture, real pairs covered above
    (tmp_path/'audit').mkdir()
    files = {}
    for split in ('train', 'val', 'test', 'train_guide_follows_road'):
        path = tmp_path / 'audit' / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in grid(split.split('_')[0])))
        files['audit/'+path.name] = sha(path)
        if split != 'train_guide_follows_road':
            path = tmp_path / f'{split}_truth.json'
            path.write_text('{}')
            files[path.name] = sha(path)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(config=CFG, files=files)))
    assert preflight(cfg)['ready']
    (tmp_path/'val_truth.json').write_text('changed')
    manifest.write_text(json.dumps(dict(config={}, files=files)))
    issues = preflight(cfg)['issues']
    assert 'Truth changed since generation: val' in issues and 'Dataset config mismatch' in issues

def test_expanded_junction_pose_geometry():
    f=base_family('junction_left',2712400,expand_junction_poses=True)
    assert tuple(name for name,_ in f['poses'])==v2.JUNCTION_POSES
    from Scenario.build_dataset import local_pose
    for name,s in f['poses']:
        ego,_=local_pose(f['route'],s)
        start,length=v2.intervention(f,name,ego)
        if name.startswith('inside_') or name=='after_5':
            assert start>=ego@f['axis']+.5-1e-9
            assert length>0
    # Find a valid family, just as the generator does. Validate all pair/frame
    # invariants, actual GT occupancy and complete six-pose grid.
    for attempt in range(50):
        try:
            rows,_,labels,_=make_family('junction_left',26122417+attempt,'expanded',[-.8,.8],
                v2.guide_offsets(CFG),['clean'],version=2,expand_junction_poses=True)
            report=validate(rows,labels)
        except ValueError:
            continue
        break
    else:
        pytest.fail('Unable to generate an expanded junction family')
    assert report['samples']==48
    assert len(road_pairs(rows))==24
    assert {r['metadata']['pose_name'] for r in rows}==set(v2.JUNCTION_POSES)
