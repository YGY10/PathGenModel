"""Frozen V2 validation only. Isolate forward ego-x bands of the observed BEV."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import load_model
from scripts.train_urban_road_pairs import CachedDataset, predict, paired_metrics, sha, write
from scripts.urban_response import road_pairs

BANDS = [(0, 20), (20, 40), (40, 60), (60, 85)]
FIELDS = ('lane_markings', 'road_boundaries', 'stop_lines', 'crosswalks')


def pieces(geometry):
    if geometry.geom_type == 'LineString':
        if geometry.length > 1e-6:
            yield list(geometry.coords)
    elif hasattr(geometry, 'geoms'):
        for part in geometry.geoms:
            yield from pieces(part)


def crop(row, lo, hi):
    # Intersect whole segments, including segments crossing both limits.
    # Preserve disconnected runs. Assign rectangle tokens by centre, without
    # cutting a closed rectangle into an invalid box.
    result = row.copy()
    region = box(lo, -10000, hi, 10000)
    for field in FIELDS[:2]:
        result[field] = []
        for obj in row[field]:
            line = LineString(obj['points'])
            for points in pieces(line.intersection(region)):
                if all(x == hi for x, _ in points) and hi != 85:
                    continue
                result[field].append(dict(obj, points=points))
    for field in FIELDS[2:]:
        result[field] = []
        for obj in row[field]:
            x = np.mean(np.asarray(obj['points'])[:, 0])
            if lo <= x < hi or x == hi == 85:
                result[field].append(obj)
    return result


def subsets(rows):
    groups = {'all': []}
    for i, row in enumerate(rows):
        m = row['metadata']
        scene = m['scene_type']
        for key in ('all', scene, scene+'/'+m['pose_name'], scene+'/'+m['quality'],
                    scene+'/'+m['pose_name']+'/'+m['quality']):
            groups.setdefault(key, []).append(i)
    return {k: np.asarray(v) for k, v in groups.items()}


def evaluate_band(pred, full, rows, truth, counts, groups):
    delta = np.linalg.norm(pred[:, 1:] - full[:, 1:], axis=-1).mean(1)
    result = {}
    for key, ix in groups.items():
        metrics = paired_metrics(pred[ix], [rows[i] for i in ix], truth)
        result[key] = {name: metrics[name] for name in (
            'samples', 'ade_valid_m', 'road_response_gain', 'exit_section_coverage',
            'road_groups', 'complete_road_groups', 'guide_output_spread_m', 'exit_lateral_mae_m')}
        result[key].update(empty_rows=int((counts[ix] == 0).sum()),
                           path_change_m=float(delta[ix].mean()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='One validation pair per scene/pose/quality')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Use --device cpu for CPU inference.')
    torch.set_num_threads(3)
    cfg = json.loads((ROOT/'configs/train_urban_response_v2_w002.json').read_text())
    data = ROOT/cfg['data_dir']
    run = ROOT/cfg['output_dir']/'paired_seed42'
    val = data/'audit/val.jsonl'
    truth_file = data/'val_truth.json'
    checkpoint = run/'best.pt'
    trained, state = load_model(checkpoint, args.device)
    prov = state['provenance']
    manifest = json.loads((data/'manifest.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    if (prov['config'] != cfg or prov['condition'] != 'paired' or prov['seed'] != 42
            or state['epoch'] != summary['best_epoch']
            or sha(data/'manifest.json') != prov['data_manifest_sha256']
            or sha(val) != prov['new_val']['sha256']
            or sha(truth_file) != manifest['files']['val_truth.json']
            or sha(ROOT/cfg['init_checkpoint']) != prov['init_sha256']):
        raise ValueError('Checkpoint, config or data mismatch')
    baseline, init = load_model(ROOT/cfg['init_checkpoint'], args.device)
    if init['epoch'] != 90:
        raise ValueError('Expected epoch90 baseline')
    with val.open() as f:
        rows = list(map(json.loads, f))
    pairs = road_pairs(rows)
    if args.smoke:
        chosen = {}
        for i, j in pairs:
            m = rows[i]['metadata']
            chosen.setdefault((m['scene_type'], m['pose_name'], m['quality']), (i, j))
        rows = [rows[i] for pair in chosen.values() for i in pair]
    truth = json.loads(truth_file.read_text())
    groups = subsets(rows)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    report = dict(split='val', smoke=args.smoke, samples=len(rows), epoch=state['epoch'],
                  baseline_sha256=prov['init_sha256'], checkpoint_sha256=sha(checkpoint),
                  val_sha256=prov['new_val']['sha256'], bands={})
    full = {}
    for band in [None, *BANDS, 'empty']:
        if band is None or band == 'empty':
            label = 'full' if band is None else 'empty'
            observed = rows
        else:
            label = f'{band[0]}_{band[1]}m'
            observed = [crop(r, *band) for r in rows]
        ds = CachedDataset(observed)
        counts = np.array([int(x['polyline_mask'].sum()) for x in ds.encoded])
        truncated = sum(sum(len(r[k]) for k in FIELDS) > 32 for r in observed)
        if band == 'empty':
            counts.fill(0)
        current = report['bands'][label] = dict(truncated_rows=truncated)
        for name, model in [('epoch90', baseline), ('w002', trained)]:
            pred = predict(model, ds, args.device, cfg['batch_size'], empty_bev=band == 'empty')
            if band is None:
                full[name] = pred
            scores = evaluate_band(pred, full[name], rows, truth, counts, groups)
            current[name] = scores
            a = scores['all']
            print(f"{label:10} {name:8} ADE={a['ade_valid_m']:.4f} gain={a['road_response_gain']} "
                  f"change={a['path_change_m']:.4f} empty={a['empty_rows']}/{len(rows)}", flush=True)
        write(out/(label+'.json'), current)
    write(out/'summary.json', report)
    print('Saved', out/'summary.json')


if __name__ == '__main__':
    main()
