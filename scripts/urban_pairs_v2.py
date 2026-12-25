"""Sampling and coverage checks specific to the second urban paired dataset."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from Scenario.build_dataset import arclength

LAYOUTS = tuple((a, b, side) for a, b in ((2, 3), (2, 4), (3, 4))
                for side in ('left', 'right'))
ADDITION_POSES = ('approach_10', 'entry', 'during_mid', 'after_5')
JUNCTION_POSES = ('approach_10', 'entry', 'inside_25', 'inside_55', 'inside_85', 'after_5')
# forward, rear, lateral, lateral offset sigma (m), point sigma (m), miss, gap
PROFILES = {
    'clean':  (85, 18, 22, 0., 0., 0., 0.),
    'medium': (65, 14, 15, .045, .015, .05, .15),
    'hard':   (45, 10, 9, .10, .035, .14, .30),
}


def validate_config(cfg):
    if cfg.get('version') != 2:
        raise ValueError('Expected urban pairs version 2')
    expected_qualities = {'clean'} if cfg.get('clean_only_pilot', False) else set(PROFILES)
    if set(cfg['qualities']) != expected_qualities or len(cfg['qualities']) != len(expected_qualities):
        raise ValueError('V2 requires clean, medium and hard, or an explicit clean-only pilot')
    for split in ('train', 'val', 'test'):
        count = cfg['families_per_kind'][split]
        if count < len(LAYOUTS) or count % len(LAYOUTS):
            raise ValueError(f'{split} needs a positive multiple of {len(LAYOUTS)} families per kind')
    for key in ('guide_start_biases_m', 'guide_end_biases_m'):
        if len(set(cfg[key])) < 2 or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f'Need distinct levels for {key}')


def layout_name(layout):
    a, b, side = layout
    return f'{a}->{b}_{side}'


def guide_offsets(cfg):
    return list(product(cfg['guide_start_biases_m'], cfg['guide_end_biases_m']))


def addition_poses(route, length):
    s = arclength(route)
    entry, mid, end = np.interp([0., length / 2, length], route[:, 0], s)
    return list(zip(ADDITION_POSES, (entry - 10, entry, mid, end + 5)))


def intervention(family, pose, ego):
    # Later poses get their own physical worlds. A common untouched neighbourhood
    # around both egos preserves the frame and the incoming tangent exactly.
    if pose in ('during_mid', 'after_5') or pose.startswith('inside_'):
        # Downstream in the exit-arm coordinate, not the ego/world x axis.
        # Keep the entire ego neighbourhood unchanged in both road variants.
        return max(float(family['start']),float(ego@family['axis']+.5)), 35.
    return family['start'], family['length']


def check_straight_target(parameters, amplitude):
    p = parameters
    i = p['entry_lane']
    sign = 1 if p['change_side'] == 'left' else -1
    shift = p['lateral_shift_m'] + amplitude
    reachable = [j for j in range(p['exit_lanes']) if abs(j - i) <= 1]
    closest = min(reachable, key=lambda j: (
        abs(shift + sign * (j - i) * p['lane_width_m']), abs(j - i), j))
    if closest != p['exit_lane']:
        raise ValueError('Road shift changes straight navigation target')


def observe(elements, ego, heading, profile, seed, junction):
    from Scenario.build_dataset import to_ego
    forward, rear, side, offset, jitter, miss, gap = PROFILES[profile]
    if junction:
        # Turning exits lie to the side of ego, often beyond the narrow strip
        # used on through roads. Keep the start of the intervention observable.
        side, forward = forward, forward + 20
    fov = dict(forward=forward, rear=rear, left=side, right=side)
    fields = dict(line='lane_markings', curb='road_boundaries',
                  stop_line='stop_lines', crosswalk='crosswalks')
    obs = {key: [] for key in fields.values()}
    events = []
    for index, obj in enumerate(elements):
        # Random decisions for another object cannot drift if clipping on one
        # of the two roads changes the number of visible points or fragments.
        rng = np.random.default_rng([seed, index])
        p = to_ego(np.asarray(obj['points']), ego, heading)
        mask = (p[:, 0] >= -rear) & (p[:, 0] <= forward) & (abs(p[:, 1]) <= side)
        if not mask.any():
            continue
        key = obj['id']
        dest = obs[fields[obj['type']]]
        if rng.random() < miss:
            events.append(dict(source_id=key, event='missing'))
            continue
        shift = rng.normal(0., offset, 2)
        confidence = 1. - miss
        if obj['type'] in ('stop_line', 'crosswalk'):
            dest.append(dict(id=key, points=(p + shift).tolist(), confidence=confidence))
            continue
        runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        for section, (a, b) in enumerate(runs):
            part = p[a:b]
            if len(part) < 2:
                continue
            s = arclength(part)
            if s[-1] < 1.:
                continue
            noise = np.random.default_rng([seed, index, section, 1])
            sections = [part]
            if noise.random() < gap and s[-1] > 10.:
                start = noise.uniform(.2, .6) * s[-1]
                end = start + noise.uniform(.06, .16) * s[-1]
                sections = [part[s < start], part[s > end]]
                events.append(dict(source_id=key, event='gap', start_m=start, end_m=end))
            for frag, points in enumerate(sections):
                if len(points) < 2:
                    continue
                ix = np.linspace(0, len(points)-1, min(65, len(points)), dtype=int)
                noisy = points[ix] + shift + noise.normal(0., jitter, (len(ix), 2))
                item = dict(id=f'{key}_{section}_{frag}', source_id=key,
                            points=noisy.tolist(), confidence=confidence)
                if obj['type'] == 'line':
                    item.update(color=obj.get('color', 'white'), line_style=obj.get('style', 'solid'))
                dest.append(item)
    return obs, events, fov


def coverage(rows, cfg, split):
    """Check actual rows after rejection sampling, including every factor cell."""
    counts = defaultdict(Counter)
    layouts = defaultdict(dict)
    for row in rows:
        m = row['metadata']
        kind, family = m['kind'], row['family_id']
        if kind.startswith('addition'):
            key = (kind, family)
            layout = layouts[kind].setdefault(family, m['layout'])
            if layout != m['layout']:
                raise ValueError(f'Layout changed within {key}')
        counts[kind, family][m['pose_name'], m['quality'], m['road_amplitude_m'],
                             m['guide_start_bias_m'], m['guide_end_bias_m']] += 1
    report = {}
    expected = cfg['families_per_kind'][split]
    if set(k for k, _ in counts) != set(cfg['kinds']):
        raise ValueError(f'{split}: unexpected or missing kinds')
    for kind in cfg['kinds']:
        poses = (ADDITION_POSES if kind.startswith('addition') else
                 (JUNCTION_POSES if cfg.get('expand_junction_poses',False) else ('approach_10', 'entry')))
        cells = Counter(product(poses, cfg['qualities'], cfg['road_amplitudes_m'][split],
                                cfg['guide_start_biases_m'], cfg['guide_end_biases_m']))
        groups = [v for (k, _), v in counts.items() if k == kind]
        if len(groups) != expected or any(v != cells for v in groups):
            raise ValueError(f'{split}/{kind}: incomplete family or factor grid')
        if kind.startswith('addition'):
            actual = Counter(layouts[kind].values())
            if actual != {layout_name(t): expected // len(LAYOUTS) for t in LAYOUTS}:
                raise ValueError(f'{split}/{kind}: unbalanced layout coverage')
            report[kind] = dict(actual)
    return report
