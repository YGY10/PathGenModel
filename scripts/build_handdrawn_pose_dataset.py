"""Experimental 7 x 20 x 4 dataset; fixed per-case World/GT/BEV across Guides.
Only prototype 01 has user-reviewed pose hypotheses. Others remain experimental.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from shapely.geometry import LineString,Point
from scene_editor import curve_points
from infer import encode_input,prepare_sample
from scripts.build_prototype_families import SPECS,stations,write
from scripts.build_pose_observation_preview import (prepare as prepare_first,extend,extend_lane_entry,unit,
    generate_frame,local,render,FIELDS,POSES)


def prepare_general(source,first=False):
    if first:return prepare_first(source)
    raw=json.loads((source/'input.json').read_text());scene=json.loads((source/'scene.json').read_text())
    dense={e['kind']:np.asarray(curve_points(e)) for e in scene['entities'] if e['kind'] in ('gt','guide')}
    gt=dense['gt'];tangent=unit(gt[1]-gt[0]);heading=float(np.arctan2(tangent[1],tangent[0]));n=np.array([-tangent[1],tangent[0]])
    gx,gto=extend(gt,16,35,tangent);guide,go=extend(dense['guide'],16,35,unit(dense['guide'][1]-dense['guide'][0]))
    gtline=LineString(gx);definitions=[]
    for field in ('lane_markings','road_boundaries'):
        for obj in raw[field]:
            p=np.asarray(obj['points']);ends=[gtline.project(Point(v))-gto for v in (p[0],p[-1])]
            if ends[0]>ends[-1]:p=p[::-1];ends=ends[::-1]
            length=float(stations(p)[-1]);near_entry=abs(ends[0])<4
            finite=field=='lane_markings' and length<12 and near_entry
            back=16 if near_entry else 0
            # Keep transverse curbs and disjoint short pieces finite; avoid
            # blindly extending every object or joining the intersection gap.
            aligned=abs(float(unit(p[-1]-p[0])@tangent))>.65
            front=20 if (length>20 and ends[-1]>55 and aligned) else 0
            if field=='road_boundaries' and aligned and length>20:front=30
            definitions.append(dict(field=field,original=copy.deepcopy(obj),points=p,origin=0,length=length,
                extended=None,finite_end=finite or front==0,back_extent_m=back,front_extent_m=front,
                entry_lateral=float(p[0]@n)))
    eligible=[d for d in definitions if d['field']=='lane_markings' and d['back_extent_m']]
    left=sorted([d for d in eligible if d['entry_lateral']>0],key=lambda d:d['entry_lateral'])
    right=sorted([d for d in eligible if d['entry_lateral']<0],key=lambda d:-d['entry_lateral'])
    offsets={}
    if left and right:
        for sign,group in [(1,left),(-1,right)]:
            for i,d in enumerate(group):offsets[d['original']['id']]=sign*(1.75+3.5*i)
    for d in definitions:
        id=d['original']['id']
        if id in offsets:d['extended'],d['origin']=extend_lane_entry(d['points'],d['back_extent_m'],d['front_extent_m'],tangent,offsets[id])
        else:d['extended'],d['origin']=extend(d['points'],d['back_extent_m'],d['front_extent_m'],tangent)
    return raw,dense,gx,gto,guide,go,heading,definitions


def frame(prepared,distance):
    row,info=generate_frame(prepared,distance)
    position=np.asarray(info['position_world']);yaw=info['yaw_rad'];gtline=LineString(prepared[2]);gto=prepared[3]
    for field in ('stop_lines','crosswalks'):
        for obj in prepared[0][field]:
            p=np.asarray(obj['points']);visible=max(gtline.project(Point(v))-gto for v in p)>=distance-3.5
            if visible:
                item=copy.deepcopy(obj);item['points']=local(p,position,yaw).tolist()
                if distance!=0:row[field].append(item)
                closed=np.r_[p,p[:1]];q=local(closed,position,yaw)
                info['fragments'].append(dict(source_id=obj['id'],field=field,world_points=closed.tolist(),local_points=q.tolist(),
                    inferred_mask=[False]*len(q),line_style='solid'))
            info['events'].append(dict(source_id=obj['id'],visible=visible,interpretation='fixed world polygon, transformed whole'))
    return row,info


def build(source,guides,output):
    import torch
    output.mkdir(parents=True,exist_ok=False);allrows=[];manifest=[];cards=[];pose_rows=[]
    for i,(suffix,title) in enumerate(SPECS):
        source_dir=next(p.parent for p in source.glob('*/input.json') if p.parent.name.endswith(suffix))
        base=prepare_general(source_dir,first=i==0);original_hash=hashlib.sha256((source_dir/'input.json').read_bytes()).hexdigest()
        folder=output/f'{i+1:02d}';folder.mkdir();cached={};samples=[]
        for variant in range(1,21):
            raw=json.loads((guides/f'{i+1:02d}'/f'guide_{variant:02d}.json').read_text())
            p=copy.deepcopy(base);p=list(p);p[0]=raw;p[1]['guide']=np.asarray(raw['reference_line'])
            p[4],p[5]=extend(p[1]['guide'],16,35,unit(p[1]['guide'][1]-p[1]['guide'][0]));p=tuple(p)
            for pose_id,d in enumerate(POSES):
                row,info=frame(p,d)
                row.update(id=f'proto_{i+1:02d}_g{variant:02d}_p{pose_id}',world_id=f'prototype_{i+1:02d}',
                    prototype_id=f'{i+1:02d}',prototype_family='addition_shared' if i in (3,4,5) else f'prototype_{i+1:02d}',
                    pose_distance_m=d,guide_variant=variant,gt_valid_mask=(~np.array(info['gt_inferred_mask'])).tolist())
                e=encode_input(prepare_sample(row),32,32)
                count=sum(len(row[f]) for f in FIELDS)
                if int(e['polyline_mask'].sum())!=count:raise ValueError('Truncated '+row['id'])
                for k,v in e.items():
                    if not torch.isfinite(v).all():raise ValueError('Nonfinite '+row['id'])
                for key in ('gt_path','reference_line'):
                    a=np.asarray(row[key]);steps=np.linalg.norm(np.diff(a,axis=0),axis=1)
                    if steps.min()<.97 or steps.max()>1.001:raise ValueError('Bad sampling '+row['id']+key)
                fixed={k:row[k] for k in FIELDS+('gt_path','navigation','gt_valid_mask')}
                if pose_id in cached:
                    assert fixed==cached[pose_id], 'Guide-dependent BEV/GT'
                else:cached[pose_id]=copy.deepcopy(fixed)
                if d==0:
                    for key in FIELDS+('gt_path','reference_line','navigation'):assert row[key]==raw[key]
                if d<0:
                    from shapely.geometry import box
                    body=box(-2.25,-.9,2.25,.9)
                    hits=[o['id'] for o in row['lane_markings'] if LineString(o['points']).intersects(body)]
                    if hits:raise ValueError('Backward body intersects '+str(hits)+' in '+row['id'])
                allrows.append(row);samples.append(row)
        for pose_id,d in enumerate(POSES):
            row,info=frame(base,d);sub=folder/f'pose_{pose_id}';sub.mkdir();write(sub/'input.json',row);write(sub/'annotation.json',info)
            pose_rows.append(dict(prototype=i+1,pose=d,objects=sum(len(row[f]) for f in FIELDS),valid_gt_points=int(sum(~np.array(info['gt_inferred_mask'])))))
        frames=[frame(base,d) for d in POSES];render(folder,base,frames)
        write(folder/'generation.json',dict(title=title,source=str(source_dir),source_sha256=original_hash,
             pose_hypotheses_user_reviewed=i==0,sample_count=80,
             limitations=['Other six pose observations are experimental extrapolations, not user-confirmed ground truth.',
                          'GT extended points excluded from training and primary metrics.',
                          'No extra XY FOV crop; finite observed gaps and polygons retained.']))
        assert hashlib.sha256((source_dir/'input.json').read_bytes()).hexdigest()==original_hash
        manifest.append(dict(prototype=f'{i+1:02d}',title=title,count=80))
        cards.append(f'<h2>{i+1:02d} {title}</h2><a href="{i+1:02d}/comparison.png"><img src="{i+1:02d}/comparison.png"></a>')
        print(title,'80 rows OK',flush=True)
    # One entire right-turn intersection held out. Addition variants share train
    # side; no Guide or pose from the held-out prototype enters optimization.
    splits={'train':[r for r in allrows if r['prototype_id']!='07'],
            'val':[r for r in allrows if r['prototype_id']=='07']}
    audit=output/'audit';audit.mkdir()
    for name,rows in {**splits,'all':allrows}.items():
        (audit/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
    train_groups={r['prototype_family'] for r in splits['train']};val_groups={r['prototype_family'] for r in splits['val']}
    assert not train_groups&val_groups
    write(output/'manifest.json',dict(status='experimental_pilot_not_validated_real_sensor_data',samples=len(allrows),cases=manifest,
          splits={k:len(v) for k,v in splits.items()},train_families=sorted(train_groups),val_families=sorted(val_groups),
          gt_extension_supervised=False,pose_checks=pose_rows,
          limitation='Single held-out prototype, seven correlated road prototypes; not proof of broad generalization.'))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>560样本位姿增广审核</title><style>body{font:16px sans-serif;margin:24px}img{width:100%}</style><h1>7原型 × 20Guide × 4位置</h1><p>以下每原型显示原Guide的四位置；20Guide共用相同BEV/GT。01位姿已审阅，其余位姿推测尚未人工确认；紫色点线为推测延伸。训练屏蔽GT延伸点。07整个原型留出验证，04–06分流均在训练侧。</p>'+''.join(cards))
    return allrows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'outputs/scene_editor');p.add_argument('--guides',type=Path,default=ROOT/'outputs/handdrawn_multiguide/20261109_v2');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.source,a.guides,a.output_dir)
