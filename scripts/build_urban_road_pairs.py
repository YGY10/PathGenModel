"""Small, family-separated urban road/Guide interventions with physical truth.

Reuses the four-arm intersection and urban lane-addition generators. Never reads
hand-drawn coordinates. Writes data and previews; does not launch training.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys
from pathlib import Path
import numpy as np
from shapely.geometry import LineString, Point, Polygon

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from World.intersection_generator import IntersectionConfig
from World.intersection_generator_v4 import build_world_v4, parse_spec, OUT, LEFT, arm_xy
from World.road_warp import ArmWarp, densify, warp_world
from Scenario.build_dataset_v4 import route_base, validate_drivable_route, sample_world_guide
from Scenario.build_dataset import arclength, at_s, local_pose, to_ego
from Scenario.build_lane_transition import make_urban_world, connection_curve, world_xy
from Dataset.audit_drivable import drivable_polygon
from Dataset.dataset import encode_sample
from scripts import urban_pairs_v2 as v2

FIELDS=('lane_markings','road_boundaries','stop_lines','crosswalks')
KINDS=('junction_left','junction_straight','junction_right',
       'addition_left','addition_straight','addition_right')


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def smooth(u):
    u=np.clip(u,0,1);return u**3*(10-15*u+6*u*u)


def normal(p):
    t=np.gradient(p,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-12)
    return np.c_[-t[:,1],t[:,0]]


def shear(p,amount,axis,start,length):
    """Invertible shear, det(J)=1: source longitudinal coordinate is unchanged."""
    p=np.asarray(p,float);axis=np.asarray(axis,float);n=np.array([-axis[1],axis[0]])
    return p+amount*smooth((p@axis-start)/length)[...,None]*n


def base_family(kind,seed, *, layout=None, expand_junction_poses=False):
    rng=np.random.default_rng(seed);nav=kind.rsplit('_',1)[1]
    if kind.startswith('junction'):
        cfg=IntersectionConfig(lane_width_m=float(rng.uniform(3.3,3.8)),
                               corner_radius_m=float(rng.uniform(8,13)))
        spec=parse_spec(seed,1,2);k={'straight':2,'left':3,'right':1}[nav]
        choices=[(a,b) for a in range(spec.num_in[0]) for b in range(spec.num_out[k])]
        rng.shuffle(choices)
        for entry,exit_ in choices:
            route,se,sx,_=route_base(cfg,spec,nav,entry,exit_)
            try:validate_drivable_route(route,cfg,spec,nav)
            except AssertionError:continue
            break
        else:raise ValueError('No drivable connection')
        world=warp_world(build_world_v4(cfg,spec),ArmWarp((0,0,0,0),(0,0,0,0)))
        road=drivable_polygon(world)
        guide,_,_,_=route_base(cfg,spec,nav,entry,exit_,True,
                               dict(handle_scale=float(rng.uniform(.85,1.05))))
        j=world['metadata']['entry_distances_m'][k]
        axis=OUT[k];start=j-4.;length=float(rng.uniform(25,38))
        exit_centers=[arm_xy(k,np.linspace(j+1,170,500),-(i+.5)*cfg.lane_width_m)
                      for i in range(spec.num_out[k])]
        route_positions=[('approach_10',se-10),('entry',se)]
        if expand_junction_poses:
            route_positions += [(f'inside_{int(frac*100)}', se+frac*(sx-se))
                                for frac in (.25,.55,.85)]
            route_positions.append(('after_5',sx+5.))
        parameters=dict(lane_width_m=cfg.lane_width_m,corner_radius_m=cfg.corner_radius_m,
                        num_in=list(spec.num_in),num_out=list(spec.num_out),entry_lane=entry,exit_lane=exit_)
    else:
        # Only the historical V1 protocol uses the seed-dependent preset.
        preset=layout or [(2,3,'right'),(2,4,'left'),(3,4,'right'),(3,4,'left')][seed%4]
        cfg,world,routes=make_urban_world(seed,preset,marking_pattern='unmarked')
        choices=[r for r in routes.values() if r['navigation']==nav]
        selected=choices[int(rng.integers(len(choices)))];entry=selected['entry_lane_index'];exit_=selected['exit_lane_index']
        route=np.asarray(selected['gt_world'])
        from dataclasses import replace
        guide=connection_curve(replace(cfg,guide_offset_m=0.,guide_start_offset_m=0.,guide_phase_m=0.),entry,exit_,True)
        x=np.arange(-90,241,.2);count=cfg.lanes_in+(cfg.lanes_out-cfg.lanes_in)*smooth(x/cfg.length_m)
        left=world_xy(x,np.zeros_like(x),cfg);right=world_xy(x,count*cfg.width_m,cfg)
        road=Polygon(np.r_[left,right[::-1]])
        zero=int(np.argmin(abs(route[:,0])));se=float(arclength(route)[zero])
        route_positions=[('approach_10',se-10),('entry',se)]
        axis=np.array([1.,0.]);start=0.;length=cfg.length_m
        exit_centers=[world_xy(np.linspace(cfg.length_m+1,180,500),
                              np.full(500,(i+.5)*cfg.width_m),cfg) for i in range(cfg.lanes_out)]
        parameters=dict(lane_width_m=cfg.width_m,length_m=cfg.length_m,entry_lanes=cfg.lanes_in,
                        exit_lanes=cfg.lanes_out,change_side=cfg.change_side,entry_lane=entry,exit_lane=exit_,
                        navigation_semantics='next maneuver preparation, not a turn within this segment')
        if layout is not None:
            route_positions=v2.addition_poses(route,cfg.length_m)
            parameters['lateral_shift_m']=cfg.lateral_shift_m
    if not road.is_valid or not road.buffer(.002).covers(LineString(route)):
        raise ValueError('Canonical route outside physical road')
    return dict(world=world,road=road,route=np.asarray(route),guide=np.asarray(guide),nav=nav,
                axis=np.asarray(axis),start=start,length=length,exit_centers=exit_centers,
                target_lane=exit_,poses=route_positions,parameters=parameters)


def visible_sections(p):
    # VCS limits apply only to new simulated observations, never to hand drawings.
    mask=(p[:,0]>=-15)&(p[:,0]<=100)&(np.abs(p[:,1])<=100)
    runs=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return [p[a:b] for a,b in runs if b-a>=2 and arclength(p[a:b])[-1]>1.]


def observe(elements,ego,heading,quality,seed):
    rng=np.random.default_rng(seed);row={k:[] for k in FIELDS};events=[]
    fields={'line':'lane_markings','curb':'road_boundaries','stop_line':'stop_lines','crosswalk':'crosswalks'}
    for obj in elements:
        p=to_ego(np.asarray(obj['points']),ego,heading);field=fields[obj['type']]
        if field in ('stop_lines','crosswalks'):
            if not ((p[:,0]>=-15)&(p[:,0]<=100)&(abs(p[:,1])<=100)).any():continue
            if quality=='fragmented':p=p+rng.normal(0,.025,(1,2))
            row[field].append(dict(id=obj['id'],points=p.tolist(),confidence=1. if quality=='clean' else .95));continue
        for section,part in enumerate(visible_sections(p)):
            if quality=='fragmented' and rng.random()<.04:
                events.append(dict(source_id=obj['id'],event='missing'));continue
            u=np.linspace(0,1,len(part));shift=tilt=bend=0.
            if quality=='fragmented' and rng.random()<.65:
                shift=float(rng.uniform(-.04,.04));tilt=float(rng.uniform(-.08,.08));bend=float(rng.uniform(-.12,.12))
                part=part+normal(part)*(shift+tilt*(2*u-1)+bend*np.sin(np.pi*u)**2)[:,None]
            keep=np.ones(len(part),bool);gap=None
            if quality=='fragmented' and arclength(part)[-1]>12 and rng.random()<.2:
                a=float(rng.uniform(.2,.65));b=a+float(rng.uniform(.04,.10));keep[(u>a)&(u<b)]=False;gap=[a,b]
            for fragment,(a,b) in enumerate(np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2)):
                if b-a<2:continue
                pp=part[a:b]
                item=dict(id=f'{obj["id"]}_{section}_{fragment}',source_id=obj['id'],points=pp.tolist(),
                          confidence=1. if quality=='clean' else .95)
                if obj['type']=='line':item.update(color=obj.get('color','white'),line_style=obj.get('style','solid'))
                row[field].append(item)
            events.append(dict(source_id=obj['id'],shift_m=shift,tilt_m=tilt,bend_m=bend,gap=gap))
    return row,events


def guide_bank(family,ego,heading,biases, *, independent=False):
    p=family['guide'];arc=arclength(p);origin=int(np.argmin(np.linalg.norm(p-ego,axis=1)))
    local_s=arc-arc[origin];weight=smooth(np.maximum(local_s,0)/25)
    if independent:
        # Smooth the normal across piecewise-linear map anchors. A discontinuous
        # normal would create a small jump at the knot for nonzero start bias.
        tangent=at_s(p,np.minimum(arc+2,arc[-1]))-at_s(p,np.maximum(arc-2,0))
        n=np.c_[-tangent[:,1],tangent[:,0]]/np.linalg.norm(tangent,axis=1,keepdims=True)
        return [p+n*(start+(end-start)*weight)[:,None] for start,end in biases]
    return [p+normal(p)*(bias*weight)[:,None] for bias in biases]


def make_family(kind,seed,family_id,amplitudes,biases,qualities, *, version=1,layout=None,expand_junction_poses=False):
    modern=version==2
    junction=kind.startswith('junction')
    if modern and not junction and layout not in v2.LAYOUTS:
        raise ValueError('V2 additions require an explicit layout')
    f=base_family(kind,seed,layout=layout,expand_junction_poses=expand_junction_poses);rows=[];controls=[];labels={};worlds={}
    if modern:
        p=f['parameters']
        actual_layout=None if junction else (p['entry_lanes'],p['exit_lanes'],p['change_side'])
        if actual_layout!=layout:
            raise ValueError('Physical layout differs from assigned slot')
        layout_tag='junction' if junction else v2.layout_name(actual_layout)
    for pose_index,(pose,s0) in enumerate(f['poses']):
        ego,heading=local_pose(f['route'],s0);nominal=to_ego(at_s(f['route'],s0+np.arange(81)),ego,heading)
        guides=guide_bank(f,ego,heading,biases,independent=modern)
        start,length=v2.intervention(f,pose,ego)
        for amplitude in amplitudes:
            if modern and kind=='addition_straight':
                v2.check_straight_target(f['parameters'],amplitude)
            deform=lambda p:shear(p,amplitude,f['axis'],start,length)
            if np.linalg.norm(deform(ego)-ego)>1e-8:raise ValueError('Intervention moved ego; common frame violated')
            route=deform(f['route']);dense_s=arclength(route);base_s=arclength(f['route'])
            origin_s=float(np.interp(s0,base_s,dense_s))
            if dense_s[-1]<origin_s+80:raise ValueError('GT insufficient; no extrapolation')
            gt=to_ego(at_s(route,origin_s+np.arange(81)),ego,heading)
            polygon=Polygon(to_ego(deform(densify(np.asarray(f['road'].exterior.coords),.25)),ego,heading))
            if not polygon.is_valid or not polygon.buffer(.002).covers(LineString(gt)):
                raise ValueError('Deformed GT outside physical road')
            elements=[]
            for obj in f['world']['physical']['elements']:
                item=copy.deepcopy(obj);p=np.asarray(obj['points'])
                item['points']=deform(densify(p,.4) if obj['type'] in ('line','curb') else p).tolist();elements.append(item)
            wid=f'{family_id}_a{amplitude:+.2f}'
            if pose in ('during_mid','after_5') or pose.startswith('inside_'):
                wid+=f'_{pose}'
            truth_key=f'{wid}_{pose}'
            worlds[wid]=dict(parameters=f['parameters'],shear=dict(amplitude_m=amplitude,axis=f['axis'].tolist(),
                              start_m=start,length_m=length),physical={'elements':elements})
            # This section is fixed for all road and Guide interventions of this pose.
            tangent=nominal[71]-nominal[69];tangent/=np.linalg.norm(tangent)
            labels[truth_key]=dict(road_polygon=list(polygon.exterior.coords),section_origin=nominal[70].tolist(),
                section_tangent=tangent.tolist(),target_lane=f['target_lane'],parameters=f['parameters'],
                label_source='physical geometry and fixed legal connection, before perception and Guide perturbations')
            exit_curves=[LineString(to_ego(deform(c),ego,heading)) for c in f['exit_centers']]
            references=[]
            for g in guides:
                reference,_=sample_world_guide(g,ego,heading)
                followed,_=sample_world_guide(deform(g),ego,heading)
                # Explicit exit-lane identity: reject ambiguous generated labels.
                for candidate in (reference,followed):
                    for point in candidate[-10::3]:
                        distances=[curve.distance(Point(point)) for curve in exit_curves]
                        target=distances[f['target_lane']]
                        others=[d for i,d in enumerate(distances) if i!=f['target_lane']]
                        if others and min(others)-target<.15:raise ValueError('Guide exit identity ambiguous')
                references.append((reference,followed))
            for quality_index,quality in enumerate(qualities):
                if modern:
                    noise_seed=int(np.random.SeedSequence([seed,pose_index,quality_index]).generate_state(1)[0])
                    observations,events,fov=v2.observe(elements,ego,heading,quality,noise_seed,junction)
                else:
                    observations,events=observe(elements,ego,heading,quality,seed+10000*pose_index+quality_index)
                    fov=dict(forward=100,rear=15,left=100,right=100)
                # Observation RNG is shared across Guide and paired road variants.
                for guide_index,(reference,followed) in enumerate(references):
                    row=dict(id=f'{truth_key}_{quality}_g{guide_index}',world_id=wid,family_id=family_id,
                        prototype_family=family_id,navigation=f['nav'],gt_path=gt.tolist(),gt_valid_mask=[True]*81,
                        reference_line=reference.tolist(),**copy.deepcopy(observations),
                        metadata=dict(scene_type='intersection' if kind.startswith('junction') else 'lane_transition',
                                      kind=kind,pose_name=pose,quality=quality,guide_variant=guide_index,
                                      road_amplitude_m=amplitude,truth_key=truth_key,
                                      road_pair_group=f'{family_id}_{pose}_{quality}_g{guide_index}',
                                      guide_group=f'{truth_key}_{quality}',vcs_fov_m=fov))
                    if modern:
                        row['metadata'].update(guide_start_bias_m=biases[guide_index][0],
                            guide_end_bias_m=biases[guide_index][1],observation_seed=noise_seed,
                            layout=layout_tag)
                    control=copy.deepcopy(row);control['reference_line']=followed.tolist()
                    rows.append(row);controls.append(control)
                labels[truth_key].setdefault('perception_events',{})[quality]=events
    return rows,controls,labels,worlds


def validate(rows,labels):
    groups={};guide_groups={};roads={};supplied=retained=0
    for r in rows:
        gt=np.asarray(r['gt_path']);g=np.asarray(r['reference_line'])
        if gt.shape!=(81,2) or g.shape!=(81,2) or np.linalg.norm(gt[0])>1e-7:raise ValueError('Path convention')
        for p in (gt,g):
            d=np.linalg.norm(np.diff(p,axis=0),axis=1)
            if not np.isfinite(p).all() or d.min()<.97 or d.max()>1.001:raise ValueError('Path arclength sampling')
        enc=encode_sample(r)
        if any(not np.isfinite(v.numpy()).all() for v in enc.values()):raise ValueError('Nonfinite model feature')
        count=sum(len(r[k]) for k in FIELDS);n=int(enc['polyline_mask'].sum());supplied+=count;retained+=n
        if n!=count:raise ValueError('32-token truncation: reduce context or inspect physical fragments')
        key=r['metadata']['truth_key']
        if key not in roads:roads[key]=Polygon(labels[key]['road_polygon']).buffer(.002)
        if not roads[key].covers(LineString(gt)):
            raise ValueError('GT outside road')
        groups.setdefault(r['metadata']['road_pair_group'],[]).append(r)
        guide_groups.setdefault(r['metadata']['guide_group'],[]).append(r)
    for group in groups.values():
        if len(group)<2 or any(r['reference_line']!=group[0]['reference_line'] or r['navigation']!=group[0]['navigation'] for r in group):
            raise ValueError('Fixed-Guide road intervention violated')
        if np.max(np.linalg.norm(np.asarray(group[0]['gt_path'])-np.asarray(group[-1]['gt_path']),axis=1))<.1:
            raise ValueError('Road intervention did not change GT')
        if 'layout' in group[0]['metadata']:
            if any(all(a[k]==b[k] for k in FIELDS) for a,b in zip(group,group[1:])):
                raise ValueError('Road intervention invisible in observed geometry')
    for group in guide_groups.values():
        if any(any(r[k]!=group[0][k] for k in (*FIELDS,'gt_path','navigation')) for r in group):
            raise ValueError('Guide intervention changed physical target or observations')
    return dict(samples=len(rows),families=len({r['family_id'] for r in rows}),road_groups=len(groups),
                guide_groups=len(guide_groups),supplied_tokens=supplied,retained_tokens=retained)


def preview(rows,labels,path,kind,quality='clean'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=[r for r in rows if r['metadata']['pose_name']=='entry' and r['metadata']['quality']==quality]
    amps=sorted({r['metadata']['road_amplitude_m'] for r in selected})
    guides=sorted({r['metadata']['guide_variant'] for r in selected})
    cases=[next(r for r in selected if r['metadata']['road_amplitude_m']==a and r['metadata']['guide_variant']==guides[len(guides)//2]) for a in amps]
    cases += [next(r for r in selected if r['metadata']['road_amplitude_m']==amps[-1] and r['metadata']['guide_variant']==g) for g in (guides[0],guides[-1])]
    fig,axes=plt.subplots(1,len(cases),figsize=(5*len(cases),6),layout='constrained')
    extent=np.concatenate([np.asarray(r[k]) for r in cases for k in ('gt_path','reference_line')])
    for ax,r in zip(axes,cases):
        for field in FIELDS:
            for obj in r[field]:
                p=np.asarray(obj['points']);p=np.r_[p,p[:1]] if field in ('stop_lines','crosswalks') else p
                ax.plot(-p[:,1],p[:,0],c={'lane_markings':'#aaaaaa','road_boundaries':'#333333','stop_lines':'#db6666','crosswalks':'#aa77bb'}[field],lw=.8)
        for field,color,style,title in [('gt_path','#159447','-','GT'),('reference_line','#e99a00','--','Guide')]:
            p=np.asarray(r[field]);ax.plot(-p[:,1],p[:,0],c=color,ls=style,lw=2,label=title)
        ax.scatter(0,0,c='black',marker='^');m=r['metadata'];ax.set_title(f'road {m["road_amplitude_m"]:+.2f}m | Guide {m["guide_variant"]}')
        ax.set_xlim(-extent[:,1].max()-5,-extent[:,1].min()+5);ax.set_ylim(-5,extent[:,0].max()+5)
        ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(kind+' | '+quality+' | road intervention: same Guide; Guide intervention: same road/GT')
    fig.savefig(path,dpi=120);plt.close(fig)


def build(cfg,output):
    version=cfg.get('version',1)
    if version==2:
        v2.validate_config(cfg)
        biases=v2.guide_offsets(cfg)
    elif version==1:
        biases=cfg['guide_biases_m']
    else:
        raise ValueError('Unknown urban road pairs version')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);(output/'audit').mkdir();(output/'previews').mkdir();(output/'worlds').mkdir()
    reports={};cards=[];family_sets={};rejections=[]
    for split,salt in [('train',0),('val',1),('test',2)]:
        all_rows=[];all_controls=[];all_labels={};family_sets[split]=set()
        count=cfg['families_per_kind'][split]
        for ki,kind in enumerate(cfg['kinds']):
            for slot in range(count):
                family_id=f'urban_pair_{split}_{kind}_{slot:03d}'
                layout=None
                if version==2:
                    family_id=f'urban_pair_v2_{split}_{kind}_{slot:03d}'
                    if kind.startswith('addition'):
                        layout=v2.LAYOUTS[slot%len(v2.LAYOUTS)]
                for attempt in range(cfg.get('max_geometry_attempts',20)):
                    seed=cfg['seed']+salt*1000000+ki*10000+slot*100+attempt
                    try:
                        rows,controls,labels,worlds=make_family(kind,seed,family_id,cfg['road_amplitudes_m'][split],
                            biases,cfg['qualities'],version=version,layout=layout,
                            expand_junction_poses=cfg.get('expand_junction_poses',False))
                        report=validate(rows,labels)
                        break
                    except ValueError as e:
                        rejections.append(dict(family=family_id,seed=seed,reason=str(e)))
                else:raise RuntimeError(f'No valid geometry for {family_id}; inspect generator and constraints: {rejections[-1]}')
                family_sets[split].add(family_id);all_rows.extend(rows);all_labels.update(labels)
                if split=='train':all_controls.extend(controls)
                write(output/'worlds'/f'{family_id}.json',dict(seed=seed,worlds=worlds))
                if slot==0:
                    for quality in cfg['qualities']:
                        dest=output/'previews'/f'{split}_{kind}_{quality}.png';preview(rows,labels,dest,kind,quality)
                        cards.append(f'<h2>{split} / {kind} / {quality}</h2><a href="previews/{dest.name}"><img src="previews/{dest.name}"></a>')
                print(f'{split} {kind} family{slot}: {report["samples"]} rows',flush=True)
        report=validate(all_rows,all_labels);reports[split]=report
        if version==2:
            report['layout_families_by_kind']=v2.coverage(all_rows,cfg,split)
        for name,rows in [(split,all_rows)]+([('train_guide_follows_road',all_controls)] if split=='train' else []):
            with (output/'audit'/f'{name}.jsonl').open('w') as f:
                for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        write(output/f'{split}_truth.json',all_labels)
    if any(family_sets[a]&family_sets[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise ValueError('Family leakage')
    write(output/'config.json',cfg);write(output/'rejections.json',rejections)
    manifest=dict(config=cfg,reports=reports,files={str(p.relative_to(output)):sha(p) for p in sorted((output/'audit').glob('*.jsonl'))},
        status='synthetic urban pilot, visual review required before scaling',training_started=False,
        environment=dict(python=sys.version.split()[0],numpy=np.__version__),
        generator_sha256=sha(Path(__file__)),
        limitations=['Two early poses only; independent parameter families share the same generation formulas.',
        'Exit lane identity screened using physical geometry; ambiguous generated cases rejected and recorded.',
        'Perception quality is a new controlled mild setting, not calibrated real-world statistics.',
        'Full road containment concerns path centre only, not vehicle dynamics or collision clearance.'])
    if version==2:
        manifest.update(v2_sha256=sha(Path(v2.__file__)),observation_profiles=v2.PROFILES)
        manifest['limitations'][0]=('Four addition poses, six junction poses including in-turn and departure. Later poses have pose-specific downstream road variants; not sequential frames.'
                                    if cfg.get('expand_junction_poses',False) else
                                    'Four addition poses, two junction poses. Later additions use pose-specific downstream shifts.')
        manifest['limitations'][2]='Synthetic perception levels and missing observations are not calibrated to sensor data.'
        for split in reports:
            name=f'{split}_truth.json'
            manifest['files'][name]=sha(output/name)
    write(output/'manifest.json',manifest)
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Urban road pairs</title><style>body{font:16px sans-serif;margin:24px}img{width:100%}</style><h1>城市道路与Guide成对监督预览</h1><p>绿GT、橙Guide。前几栏固定Guide改变道路，最后两栏固定道路/GT改变Guide。道路先于Guide生成。每侧片段为新模拟观测；无用户手绘数据。请先检查连接与目标车道。</p>'+''.join(cards))
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/urban_road_pairs_v1.json');p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();print(json.dumps(build(json.loads(args.config.read_text()),args.output_dir)['reports'],indent=2))
