"""Normalize matrix-lite exports without changing geometry or loading a model.

The portable profile records protocol definitions. Raw confidence scales are
source contracts, never guessed from the observed range of values.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math

from Dataset.input import GEOMETRY_KEYS, prepare_sample


def validate_profile(profile):
    if profile.get('version') != 1:
        raise ValueError('Unsupported normalization profile version')
    if profile.get('coordinate_system') != dict(name='anchor_ego', x='forward', y='left', unit='m'):
        raise ValueError('Profile must declare anchor_ego / x forward / y left / metres')
    if not profile.get('source_schema') or not profile.get('id'):
        raise ValueError('Profile requires source_schema and id')
    for table, allowed in [('colors', {'unknown', 'white', 'yellow'}),
                           ('markings', {'unknown', 'solid', 'dashed'})]:
        for key, rule in profile[table].items():
            if str(int(key)) != key or rule.get('target') not in allowed:
                raise ValueError(f'Invalid {table} mapping: {key} -> {rule}')
    for field in GEOMETRY_KEYS:
        rule = profile['confidence'][field]
        scale = rule['scale']
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f'Invalid confidence scale for {field}')
        if not isinstance(rule['integer'], bool):
            raise ValueError(f'Invalid confidence integer flag for {field}')
    _score(profile['default_confidence'], 1, False, 'default_confidence')


def _score(value, scale, integer, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be numeric')
    if not math.isfinite(value) or not 0 <= value <= scale or (integer and value != int(value)):
        raise ValueError(f'{name} must be {"an integer " if integer else ""}in [0,{scale:g}]')
    return float(value / scale)


def normalize_sample(raw, profile, navigation=None):
    """Return a standard inference row and semantic audit; leave raw untouched.

    GT and source metadata are retained for review only. There is no training
    admission decision here, no coordinate transform and no FOV truncation.
    """
    validate_profile(profile)
    if not isinstance(raw, dict) or raw.get('schema') != profile['source_schema']:
        raise ValueError(f"Expected schema {profile['source_schema']!r}")
    if raw.get('coordinate_system') != profile['coordinate_system']:
        raise ValueError('Expected anchor_ego coordinates: x forward, y left, unit m; transform upstream')
    nav = raw.get('navigation') if navigation is None else navigation
    if nav not in ('straight', 'left', 'right'):
        raise ValueError('navigation is unconfirmed; supply a confirmed straight/left/right explicitly')
    row = deepcopy(raw)
    row.pop('source_geometry', None)  # This diagnostic copy can use a different frame.
    row['navigation'] = nav
    warnings, changes, enums, defaults = [], [], [], []
    if navigation is not None:
        warnings.append(f'navigation explicitly overridden: {raw.get("navigation")} -> {navigation}')
    for issue in raw.get('quality_issues') or []:
        warnings.append(f'source quality issue: {issue}')
    if raw.get('training_eligible') is False:
        warnings.append('Source is marked training_eligible=false; inference acceptance does not change this')
    if raw.get('manual_review') == 'pending':
        warnings.append('Source manual_review=pending; this conversion is not training approval')

    for field in GEOMETRY_KEYS:
        objects = row.get(field, [])
        if not isinstance(objects, list):
            raise ValueError(f'{field} must be a list')
        for index, obj in enumerate(objects):
            label = f'{field}[{index}]'
            if not isinstance(obj, dict):
                raise ValueError(f'{label} must be an object')
            def assign(key, value, reason):
                if obj.get(key) != value or key not in obj:
                    changes.append(dict(object=label, id=obj.get('id'), attribute=key,
                                        before=obj.get(key), after=value, reason=reason))
                obj[key] = value
            rule = profile['confidence'][field]
            if obj.get('raw_confidence') is not None:
                confidence = _score(obj['raw_confidence'], rule['scale'], rule['integer'], label+'.raw_confidence')
                assign('confidence', confidence, f"raw_confidence / {rule['scale']:g}")
            elif obj.get('confidence') is not None:
                assign('confidence', _score(obj['confidence'], 1, False, label+'.confidence'), 'standard confidence')
            else:
                assign('confidence', profile['default_confidence'], 'explicit profile fallback')
                defaults.append(label)
            if field not in GEOMETRY_KEYS[:2]:
                continue
            for source_key, target_key, table, allowed in [
                ('raw_color', 'color', 'colors', {'unknown','white','yellow'}),
                ('raw_marking', 'line_style', 'markings', {'unknown','solid','dashed'}),
            ]:
                code = obj.get(source_key)
                if code is None:
                    target = obj.get(target_key, 'unknown')
                    if target not in allowed:
                        raise ValueError(f'{label}.{target_key} is unsupported: {target!r}')
                    assign(target_key, target, 'standard attribute or unknown')
                    if target == 'unknown':
                        warnings.append(f'{label}: no usable {source_key}/{target_key}')
                    continue
                if isinstance(code, bool) or not isinstance(code, int):
                    raise ValueError(f'{label}.{source_key} must be an integer protocol code')
                mapping = profile[table].get(str(code))
                target = mapping['target'] if mapping else 'unknown'
                # Single solid/dashed and white/yellow are represented exactly.
                coarse = table == 'markings' and target != 'unknown' and code not in (2,4)
                enums.append(dict(object=label, attribute=target_key, raw=code,
                                  source_name=mapping['name'] if mapping else 'unrecognized',
                                  target=target, coarse_mapping=coarse))
                assign(target_key, target, 'verified protocol mapping' if mapping else 'unrecognized raw code')
                if target == 'unknown':
                    warnings.append(f'{label}: {source_key}={code} remains unknown')
                elif coarse:
                    warnings.append(f'{label}: {mapping["name"]} reduced to {target}')
        row[field] = objects
    if defaults:
        warnings.append(f'{len(defaults)} objects missing confidence; profile fallback applied')
    row = prepare_sample(row)
    audit = dict(profile=profile['id'], navigation_source='explicit_override' if navigation is not None else 'source',
                 original_navigation=raw.get('navigation'), changes=changes, enum_mappings=enums,
                 unknown_attributes=[item for item in enums if item['target']=='unknown'],
                 coarse_attributes=[item for item in enums if item['coarse_mapping']],
                 confidence_fallback_objects=defaults, warnings=warnings,
                 source_training_eligible=raw.get('training_eligible'), source_manual_review=raw.get('manual_review'),
                 training_admission='not_evaluated',
                 geometry_policy='preserve_aligned_points_guide_and_gt; no transform, crop or extrapolation',
                 semantic_counts={field:{key:dict(Counter(obj[key] for obj in row[field]))
                                         for key in ('color','line_style')} for field in GEOMETRY_KEYS[:2]},
                 confidence_ranges={field:dict(min=min(obj['confidence'] for obj in row[field]),
                                               max=max(obj['confidence'] for obj in row[field]))
                                    for field in GEOMETRY_KEYS if row[field]})
    return row, audit
