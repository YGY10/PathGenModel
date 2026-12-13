"""Run matched fixed-LR V1 paired training with and without response supervision."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_urban_road_pairs import preflight, run


def arm_config(base, arm):
    cfg = copy.deepcopy(base)
    cfg['output_dir'] = str(Path(cfg['output_dir']) / arm)
    if arm == 'A':
        cfg['response_weight'] = 0.
    return cfg


def compare(paths):
    def read(folder, name):
        return json.loads((folder/name).read_text())

    a, b = (read(p, 'provenance.json') for p in paths.values())
    for key in ('seed','condition','new_train','new_val','old_train','old_val','init_sha256','source_hashes'):
        if a[key] != b[key]:
            raise ValueError(f'Unmatched {key}')
    settings = lambda d: {k:v for k,v in d['config'].items() if k not in ('output_dir','response_weight')}
    if settings(a) != settings(b) or a['config']['response_weight'] or b['config']['response_weight'] <= 0:
        raise ValueError('Mismatch in A/B configuration')
    with np.load(paths['A']/'test_predictions.npz') as x, np.load(paths['B']/'test_predictions.npz') as y:
        np.testing.assert_array_equal(x['ids'], y['ids'])
        np.testing.assert_allclose(x['before'], y['before'], atol=1e-5, rtol=1e-6)
    result = {}
    for arm, path in paths.items():
        summary = read(path, 'summary.json')
        history = [json.loads(line) for line in (path/'history.jsonl').read_text().splitlines()]
        if [r['epoch'] for r in history] != list(range(1, a['config']['epochs']+1)):
            raise ValueError(f'Incomplete training history for {arm}')
        if any(r['lr'] != a['config']['learning_rate'] for r in history):
            raise ValueError('Learning rate changed')
        selected = summary['selected']
        result[arm] = dict(best_epoch=summary['best_epoch'],
            last_train_gain=history[-1]['paired_train']['road_response_gain'],
            last_val_gain=history[-1]['val']['road_response_gain'],
            test_ade_m=selected['ade_valid_m'],test_gain=selected['road_response_gain'],
            test_exit_mae_m=selected['exit_lateral_mae_m'],
            test_outside=selected['centerline_outside_case_fraction'],
            test_guide_spread_m=selected['guide_output_spread_m'],
            old_ade_m=summary['old_selected']['ade_valid_m'],passes=summary['passes_registered_criteria'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/train_urban_response_ab.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu','cuda'))
    parser.add_argument('--arm', choices=('both','A','B'), default='both')
    parser.add_argument('--resume', action='store_true', help='Continue incomplete runs from last.pt and skip finished runs')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    base = json.loads(args.config.read_text())
    if (base.get('architecture') != 'v1' or not base.get('fixed_lr') or base.get('response_weight',0) <= 0
            or not base.get('track_train_response') or base.get('early_stop_patience') != 0):
        parser.error('Expected fixed-LR V1 config with positive response weight, train monitoring and no early stopping')
    configs = {arm:arm_config(base, arm) for arm in ('A','B')}
    paths = {arm:Path(cfg['output_dir'])/f'paired_seed{args.seed}' for arm,cfg in configs.items()}
    arms = list(paths) if args.arm == 'both' else [args.arm]
    for arm in arms:
        path = paths[arm]
        print(f"{arm}  weight={configs[arm]['response_weight']}  {path}", flush=True)
        if path.exists() and any(path.iterdir()):
            if not args.resume:
                parser.error(f'{path} exists. Use --resume to continue or choose another output directory.')
            saved = json.loads((path/'provenance.json').read_text())
            if saved['config'] != configs[arm] or saved['seed'] != args.seed:
                parser.error(f'{arm} configuration differs from the existing run')
            if not (path/'last.pt').exists():
                parser.error(f'{arm} has no completed epoch to resume')
    report = preflight(base)
    if not report['ready']:
        parser.error(str(report['issues']))
    print('Data and pair checks passed.', flush=True)
    if args.check_only:
        return
    for arm in arms:
        path = paths[arm]
        if args.resume and (path/'summary.json').is_file() and (path/'test_predictions.npz').is_file():
            print(f'{arm} already complete, skipping.', flush=True)
            continue
        previous = path/'last.pt'
        run(configs[arm], 'paired', args.seed, args.device or base['device'],
            previous if args.resume and previous.is_file() else None)
    if all((p/'summary.json').is_file() and (p/'test_predictions.npz').is_file() for p in paths.values()):
        comparison = compare(paths)
        dest = Path(base['output_dir'])/f'comparison_seed{args.seed}.json'
        text = json.dumps(comparison, indent=2, allow_nan=False)
        if not dest.exists():
            with dest.open('x') as f:
                f.write(text+'\n')
        elif json.loads(dest.read_text()) != comparison:
            raise FileExistsError(f'Different comparison already exists: {dest}')
        print(text, flush=True)
        print('Comparison:', dest)


if __name__ == '__main__':
    main()
