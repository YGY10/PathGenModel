"""Fit three approved urban road variants with exactly one fixed Guide.

This intentionally evaluates TRAINING FIT, with no held-out validation and no
old replay. Success establishes capacity on these three inputs, not generalization.
Model, encoder, dropout and original XY PathLoss are inherited unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Model.pathgen_model_v1 import ModelConfig, PathGenModel
from Model.losses import PathLoss, PathLossConfig
from scripts.prepare_urban_road_response_pilot import feature_fingerprint
from scripts.review_urban_road_response_pilot import paired_metrics, section_value
from scripts.train_handdrawn_pilot import CachedDataset, predict


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def select_rows(rows, prototype, guide_variant):
    selected = [copy.deepcopy(r) for r in rows
                if r['prototype_id'] == prototype and r['guide_variant'] == guide_variant]
    selected.sort(key=lambda r: r['road_shift_m'])
    if len(selected) != 3 or [r['road_shift_m'] for r in selected] != [-1., 0., 1.]:
        raise ValueError('Expected exactly three roads at -1/0/+1m')
    first = selected[0]
    for r in selected:
        for key in ('reference_line', 'navigation', 'road_response_section'):
            if r[key] != first[key]:
                raise ValueError('Fixed input/section differs: '+key)
        if r.get('pose_distance_m') != 0 or not all(r.get('gt_valid_mask', [])) or len(r.get('gt_valid_mask', [])) != 81:
            raise ValueError('Expected original pose and 81 valid GT points')
        if sum(len(r[k]) for k in ('lane_markings', 'road_boundaries', 'stop_lines', 'crosswalks')) > 32:
            raise ValueError('Polyline truncation would invalidate this diagnostic')
    if len({feature_fingerprint(r) for r in selected}) != 3:
        raise ValueError('Road variants collapse to identical encoded inputs')
    gt = paired_metrics(np.asarray([r['gt_path'] for r in selected]), selected)
    if gt['exit_cross_section_coverage'] != 1 or gt['valid_response_pairs'] != 1 or not np.isclose(gt['paired_exit_gain_mean'], 1):
        raise ValueError('GT response sanity check failed')
    return selected


def passes(metrics, thresholds):
    gain = metrics['paired_exit_gain_mean']
    return bool(metrics['exit_cross_section_coverage'] == 1
                and metrics['valid_response_pairs'] == 1
                and gain is not None and thresholds['gain_min'] <= gain <= thresholds['gain_max']
                and metrics['ade_m'] <= thresholds['ade_m']
                and metrics['exit_lateral_mae_m'] is not None
                and metrics['exit_lateral_mae_m'] <= thresholds['exit_lateral_mae_m'])


def plot(rows, arrays, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), layout='constrained')
    for i, r in enumerate(rows):
        for row in range(2):
            ax = axes[row, i]
            for field, color in [('lane_markings', '#a7adb4'), ('road_boundaries', '#555555'),
                                 ('stop_lines', '#448cce'), ('crosswalks', '#5dbcc2')]:
                for obj in r[field]:
                    p = np.asarray(obj['points'])
                    if field in ('stop_lines', 'crosswalks'):
                        p = np.r_[p, p[:1]]
                    ax.plot(-p[:, 1], p[:, 0], color=color, lw=.8)
            for path, color, label in [(r['reference_line'], '#e4a01a', 'Fixed Guide'),
                                       (r['gt_path'], '#15965b', 'GT'),
                                       (arrays['baseline'][i], '#9771b2', 'Baseline'),
                                       (arrays['best'][i], '#d34242', 'Best training ADE')]:
                p = np.asarray(path)
                ax.plot(-p[:, 1], p[:, 0], color=color, lw=1.6, label=label)
            if row:
                c = np.asarray(r['road_response_section']['center'])
                ax.set_xlim(-c[1]-7, -c[1]+7)
                ax.set_ylim(c[0]-5, c[0]+5)
            ax.set_aspect('equal'); ax.grid(alpha=.2)
            ax.set(title=f'Road {r["road_shift_m"]:+.0f} m / '+('exit' if row else 'full horizon'),
                   xlabel='Right (-ego y), m', ylabel='Forward (ego x), m')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Single prototype / three TRAINING inputs / not a generalization test')
    fig.savefig(destination, dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    for name, paths in [('GT', np.asarray([r['gt_path'] for r in rows])), *arrays.items()]:
        values = [section_value(p, r['road_response_section']) for p, r in zip(paths, rows)]
        ax.plot([-1, 0, 1], [np.nan if v is None else v for v in values], 'o-', label=name)
    ax.set(xlabel='Road intervention, m', ylabel='Exit lateral coordinate, m', title='Same world cross section')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(destination.with_name('response.png'), dpi=140); plt.close(fig)


def plot_history(history, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = [r['step'] for r in history]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained', sharex=True)
    axes[0].plot(steps, [r['training']['ade_m'] for r in history], label='Training ADE, eval mode')
    axes[0].axhline(.05, color='green', ls='--', label='0.05 m threshold')
    axes[0].set(ylabel='ADE, m', title='Three training inputs / no independent validation')
    axes[1].plot(steps, [r['training']['paired_exit_gain_mean'] for r in history], label='Paired exit gain')
    axes[1].axhspan(.8, 1.2, color='green', alpha=.12)
    axes[1].axhline(1, color='green', ls='--')
    axes[1].set(xlabel='Optimizer steps', ylabel='Road response gain')
    for ax in axes:
        ax.grid(alpha=.2); ax.legend()
    fig.savefig(destination, dpi=140); plt.close(fig)


def run(cfg, check_only=False):
    source = Path(cfg['source_path']); init = Path(cfg['init_checkpoint'])
    for path, expected in [(source, cfg['source_sha256']), (init, cfg['init_sha256'])]:
        if digest(path) != expected:
            raise ValueError('Asset SHA mismatch: '+str(path))
    rows = select_rows([json.loads(s) for s in source.read_text().splitlines() if s.strip()],
                       cfg['prototype_id'], cfg['guide_variant'])
    dataset = CachedDataset(rows)
    for key in ('guide', 'navigation'):
        if not all(torch.equal(dataset[0][key], item[key]) for item in dataset.encoded):
            raise ValueError('Encoded fixed input changed: '+key)
    saved = torch.load(init, map_location='cpu', weights_only=False)
    if saved['epoch'] != 90:
        raise ValueError('Expected epoch90 baseline')
    provenance = dict(source_path=str(source), source_sha256=digest(source), init_path=str(init),
                      init_sha256=digest(init), init_epoch=saved['epoch'], ids=[r['id'] for r in rows],
                      model=saved['config']['model'], loss=saved['config'].get('loss', {}),
                      source_code_sha256={p:digest(ROOT/p) for p in ('Model/pathgen_model_v1.py', 'Model/losses.py', 'Dataset/dataset.py')},
                      scope='Three training inputs; no independent validation, replay or generalization claim.',
                      runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
                      encoded_polyline_counts=[int(x['polyline_mask'].sum()) for x in dataset.encoded])
    if check_only:
        print(json.dumps(provenance, indent=2)); return provenance
    if cfg['max_steps'] < 1 or cfg['evaluate_every'] < 1 or cfg['success_checks'] < 1:
        raise ValueError('Positive step/evaluation/success budgets required')
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; explicitly select CPU in a new experiment config')
    torch.set_num_threads(cfg['cpu_threads'])
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    if device.type == 'cuda': torch.cuda.manual_seed_all(cfg['seed'])
    model = PathGenModel(ModelConfig(**provenance['model'])).to(device)
    model.load_state_dict(saved['model'], strict=True)
    criterion = PathLoss(PathLossConfig(**provenance['loss']))
    batch = {k:v.to(device) for k,v in default_collate(dataset.encoded).items()}
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=False)
    write(out/'config.json', cfg); write(out/'provenance.json', provenance)
    (out/'fit.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    arrays = {}; metrics = {}; history = []; best = float('inf'); best_step = 0; streak = 0

    def evaluate():
        p = predict(model, dataset, device, 3)
        return p, paired_metrics(p, rows)

    def checkpoint(step):
        return dict(epoch=step, optimizer_steps=step, config=dict(model=provenance['model'], loss=provenance['loss']),
                    model=model.state_dict(), optimizer=optimizer.state_dict(), provenance=provenance,
                    experiment_config=cfg, selection='minimum training ADE; not validation')

    arrays['baseline'], metrics['baseline'] = evaluate()
    arrays['best'] = arrays['baseline'].copy(); metrics['best'] = metrics['baseline']
    best = metrics['baseline']['ade_m']; torch.save(checkpoint(0), out/'best.pt')
    start = time.monotonic()
    for step in range(1, cfg['max_steps']+1):
        lr = cfg['learning_rate'] * (cfg['lr_drop_factor'] if step > cfg['lr_drop_step'] else 1)
        for group in optimizer.param_groups: group['lr'] = lr
        model.train(); optimizer.zero_grad(set_to_none=True)
        prediction = model.forward_batch(batch)
        loss = criterion(prediction, batch['gt_path'], valid_mask=batch['gt_valid_mask'])['total']
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        if step % cfg['evaluate_every'] and step != cfg['max_steps']:
            continue
        p, m = evaluate()
        if m['ade_m'] < best:
            best = m['ade_m']; best_step = step
            arrays['best'] = p.copy(); metrics['best'] = m
            torch.save(checkpoint(step), out/'best.pt')
        passed = passes(m, cfg['thresholds']); streak = streak+1 if passed else 0
        record = dict(step=step, loss=float(loss.detach()), learning_rate=lr, elapsed_seconds=time.monotonic()-start,
                      training=m, passes=passed, consecutive_passes=streak)
        history.append(record)
        with (out/'history.jsonl').open('a') as stream: stream.write(json.dumps(record, allow_nan=False)+'\n')
        print(f'step {step}/{cfg["max_steps"]} train_ADE={m["ade_m"]:.5f}m exit_MAE={m["exit_lateral_mae_m"]} '
              f'gain={m["paired_exit_gain_mean"]} coverage={m["exit_cross_section_coverage"]:.2f} pass={passed}', flush=True)
        if streak >= cfg['success_checks']:
            break
    arrays['last'], metrics['last'] = evaluate(); torch.save(checkpoint(step), out/'last.pt')
    selected = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'], strict=True)
    arrays['best_empty_bev'] = predict(model, dataset, device, 3, empty_bev=True)
    metrics['best_empty_bev'] = paired_metrics(arrays['best_empty_bev'], rows)
    np.savez_compressed(out/'predictions.npz', ids=np.asarray(provenance['ids']), **arrays)
    result = dict(status='complete', best_step=best_step, actual_steps=step, elapsed_seconds=time.monotonic()-start,
                  best_passes=passes(metrics['best'], cfg['thresholds']), stable_success=streak >= cfg['success_checks'],
                  thresholds=cfg['thresholds'], metrics=metrics,
                  limitations=[provenance['scope'], 'Observed fragments and intended GT are reviewed deformation hypotheses, not a physical road map.',
                               'No old-task preservation, new layouts, other poses, vehicle safety or 0.05m generalization demonstrated.',
                               'Failure under this optimization budget alone does not prove architecture incapacity.'])
    write(out/'summary.json', result)
    plot(rows, arrays, out/'comparison.png')
    plot_history(history, out/'history.png')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/urban_single_prototype_fit_v1.json')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.check_only)
