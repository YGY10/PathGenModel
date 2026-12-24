"""Shared standard-input validation and exact training-time encoding.

No model loading. Importing validation alone does not import PyTorch; encoder
imports are lazy so geometry consumers can use the same normalized JSON.
"""
from __future__ import annotations
import numpy as np


GEOMETRY_KEYS = ('lane_markings', 'road_boundaries', 'stop_lines', 'crosswalks')


def xy_array(value, name, minimum=1):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < minimum or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain at least {minimum} finite [x,y] points')
    return a


def prepare_sample(raw, resample_guide=False):
    """Accept compact user JSON or a dataset row. GT is optional, never an input."""
    row = dict(raw)
    row['navigation'] = row.get('navigation', row.get('nav'))
    guide = xy_array(row.get('reference_line', row.get('guide')), 'guide', 2)
    if resample_guide:
        # Sample the first 80 metres; never stretch a short guide to 80 metres.
        guide = guide[np.r_[True, np.linalg.norm(np.diff(guide, axis=0), axis=1) > 1e-9]]
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
        if arc[-1] < 80 - 1e-6:
            raise ValueError('--resample-guide requires a guide at least 80 m long')
        guide = np.column_stack([np.interp(np.arange(81), arc, guide[:, k]) for k in range(2)])
    if guide.shape != (81, 2):
        raise ValueError('Guide must have 81 points; use --resample-guide for an arbitrary polyline >=80 m')
    row['reference_line'] = guide.tolist()
    for key in GEOMETRY_KEYS:
        objects = row.get(key, [])
        if not isinstance(objects, list):
            raise ValueError(f'{key} must be a list of objects with a points field')
        for i, obj in enumerate(objects):
            if not isinstance(obj, dict):
                raise ValueError(f'{key}[{i}] must be an object with a points field')
            a = xy_array(obj.get('points'), f'{key}[{i}].points', 3 if key in GEOMETRY_KEYS[2:] else 2)
            if key in GEOMETRY_KEYS[2:]:
                if len(np.unique(a, axis=0)) < 3:
                    raise ValueError(f'{key}[{i}] needs at least 3 distinct polygon vertices')
            confidence = float(obj.get('confidence', 1.))
            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f'{key}[{i}].confidence must be in [0,1]')
        row[key] = objects
    if 'gt_path' in row:
        if xy_array(row['gt_path'], 'gt_path').shape != (81, 2):
            raise ValueError('Optional gt_path must have 81 points')
    return row


def encode_input(row, max_lines, max_points):
    # The existing dataset encoder validates GT. A local placeholder allows us to
    # reuse its feature calculation; remove it before calling the model.
    from Dataset.dataset import encode_sample
    encoded = encode_sample({**row, 'gt_path': row.get('gt_path', row['reference_line'])},
                            max_lines=max_lines, max_points=max_points)
    encoded.pop('gt_path')
    return encoded



def inspect_input(row, max_lines=32, max_points=32):
    """Audit exactly the objects selected by the existing dataset encoder."""
    from Dataset.dataset import _objects
    encoded = encode_input(row, max_lines, max_points)
    if not all(np.isfinite(v.numpy()).all() for v in encoded.values()):
        raise ValueError('Encoding produced a non-finite feature')
    lookup = {id(obj):(field,index) for field in GEOMETRY_KEYS for index,obj in enumerate(row[field])}
    selected = _objects(row, max_lines)
    retained = []
    selected_keys = set()
    for token, (_,obj) in enumerate(selected):
        field,index = lookup[id(obj)]
        selected_keys.add((field,index))
        retained.append(dict(token_index=token,field=field,input_index=index,
                             id=obj.get('id'),source_id=obj.get('source_id')))
    dropped = [dict(field=field,input_index=index,id=obj.get('id'),source_id=obj.get('source_id'))
               for field in GEOMETRY_KEYS for index,obj in enumerate(row[field])
               if (field,index) not in selected_keys]
    def path_stats(points):
        a=np.asarray(points,float);steps=np.linalg.norm(np.diff(a,axis=0),axis=1)
        return dict(points=len(a),chord_length_m=float(steps.sum()),
                    step_min_m=float(steps.min()),step_max_m=float(steps.max()),
                    start=a[0].tolist(),end=a[-1].tolist())
    report = dict(max_lines=max_lines,max_points=max_points,
                  supplied_objects={field:len(row[field]) for field in GEOMETRY_KEYS},
                  retained_objects={field:int((encoded['polyline_attr'][:,i]*encoded['polyline_mask']).sum())
                                    for i,field in enumerate(GEOMETRY_KEYS)},
                  retained=retained,dropped=dropped,guide=path_stats(row['reference_line']),
                  feature_shapes={k:list(v.shape) for k,v in encoded.items()},gt_used_as_model_input=False)
    if 'gt_path' in row:report['gt']=path_stats(row['gt_path'])
    report['encoded_lane_semantics'] = dict(zip(('yellow','white','solid','dashed'),
        [int(v) for v in encoded['polyline_attr'][:,5:9].sum(0)]))
    return report,encoded
