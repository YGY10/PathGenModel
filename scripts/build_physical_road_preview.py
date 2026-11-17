"""Independent parametric roads -> fixed routes -> Guide and perceived fragments.
Review-only output; no hand-drawn coordinates are read and no training is run.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box as road_box
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_prototype_families import write, at, stations, normal, check, plot
from scene_editor import sample_guide

KINDS=[('dedicated_right','右转专用道','right'),('junction_left','路口左转','left'),
       ('junction_straight','路口直行','straight'),('addition_right','增道右侧目标','right'),
       ('addition_straight','增道中间目标','straight'),('addition_left','增道左侧目标','left'),
       ('junction_right','路口右转','right')]

def smooth(t):
    t=np.clip(t,0,1);return t**3*(10-15*t+6*t*t)

def make_world(kind,seed):
    rng=np.random.default_rng(seed)
    width=float(rng.uniform(3.3,3.8));n_in=int(rng.integers(2,4))
    added=int(rng.integers(1,3)) if kind.startswith('addition') else 0
    n_out=n_in+added;begin=float(rng.uniform(7,15));length=float(rng.uniform(35,50))
    angle=0. if kind.startswith('addition') else float(rng.uniform(25,55))*np.pi/180
    if kind in ('junction_right','dedicated_right'):angle=-angle
    if kind=='junction_straight':angle=float(rng.uniform(-8,8))*np.pi/180
    if kind=='dedicated_right':begin=float(rng.uniform(2,6));length=float(rng.uniform(22,32))
    s=np.arange(-20,160.01,.1);q=smooth((s-begin)/length)
    theta=angle*q + float(rng.uniform(-.025,.025))*smooth((s-55)/65)
    tangent=np.c_[np.cos(theta),np.sin(theta)]
    backbone=np.cumsum(tangent*.1,axis=0);backbone-=backbone[np.argmin(abs(s))]
    normals=np.c_[-np.sin(theta),np.cos(theta)]
    # Lane slots counted from the left. Ego starts in the rightmost entry lane.
    entry=n_in-1
    if kind=='addition_left':exit_lane=max(0,entry-1)
    elif kind=='addition_right':exit_lane=n_out-1
    else:exit_lane=entry
    offsets=np.full(len(s),0.)
    if added:offsets=(entry-exit_lane)*width*q
    route=backbone+offsets[:,None]*normals
    start=np.argmin(abs(s));gt=np.asarray(sample_guide(route[start:],'GT'))
    left=np.full(len(s),(n_in-.5)*width)
    right=-width/2-added*width*q
    road=Polygon(np.r_[backbone+left[:,None]*normals,(backbone+right[:,None]*normals)[::-1]])
    if not road.is_valid or not road.buffer(1e-7).covers(LineString(gt)):raise ValueError('invalid road/route')
    elements=[]
    def add(id,field,p,road_station=None,**attrs):
        if len(p)>1:
            obj=dict(id=id,field=field,points=np.asarray(p).tolist(),**attrs)
            if road_station is not None:obj['road_station_m']=np.asarray(road_station).tolist()
            elements.append(obj)
    for side,offset in [('left',left),('right',right)]:
        p=backbone+offset[:,None]*normals
        add(side+'_curb','road_boundaries',p,road_station=s,confidence=.99)
        add(side+'_edge','lane_markings',p,road_station=s,confidence=.99,color='white',line_style='solid')
    # Junction paint ends before its connector. Addition separators have a shared
    # physical unmarked span; this is distinct from later perception dropout.
    blank_start=begin+length*float(rng.uniform(.10,.20))
    blank_end=begin+length*float(rng.uniform(.76,.88))
    for lane in range(n_out-1):
        off=(entry-lane-.5)*width
        p=backbone+off*normals
        existence=s>=begin+length if lane>=n_in-1 else np.ones(len(s),bool)
        if kind=='dedicated_right':masks=[('continuous',existence)]
        else:
            b0,b1=(blank_start,blank_end) if added else (begin,begin+length)
            masks=[('before',existence&(s<=b0)),('after',existence&(s>=b1))]
        for part,mask in masks:add(f'separator_{lane}_{part}','lane_markings',p[mask],road_station=s[mask],confidence=.99,color='white',line_style='dashed')
    # Independent physical boxes on the incoming arm, not copied observations.
    if kind.startswith('junction'):
        for field,id,position,depth in [('stop_lines','stop',begin-1,.4),('crosswalks','cross',begin+2,3.)]:
            j=int(np.argmin(abs(s-position)));c=backbone[j];t=tangent[j];n=normals[j]
            box=[c+a*t+b*n for a,b in [(-depth/2,-width/2),(depth/2,-width/2),(depth/2,(n_in-.5)*width),(-depth/2,(n_in-.5)*width)]]
            add(id,field,box,confidence=.99)
    if kind.startswith('junction'):
        # Add a physical transverse two-lane road. Its union opens the main-road
        # curbs at the junction; side-arm boundaries are clipped at that opening.
        junction_s=begin+length*.5
        mid=backbone[int(np.argmin(abs(s-junction_s)))]
        cross=road_box(mid[0]-width,mid[1]-38,mid[0]+width,mid[1]+38)
        corridor=road
        road=road.union(cross)
        rebuilt=[]
        def pieces(line,area):
            cut=line.difference(area.buffer(1e-6))
            return [cut] if cut.geom_type=='LineString' else list(getattr(cut,'geoms',[]))
        for obj in elements:
            if obj['field'] not in ('lane_markings','road_boundaries'):
                rebuilt.append(obj);continue
            source=LineString(obj['points']);arc=stations(np.asarray(obj['points']))
            for part,line in enumerate(pieces(source,cross)):
                if line.length<.5:continue
                pp=np.asarray(line.coords);item=copy.deepcopy(obj)
                positions=[source.project(Point(v)) for v in pp]
                item.update(id=obj['id']+f'_arm{part}',points=pp.tolist(),
                            road_station_m=np.interp(positions,arc,obj['road_station_m']).tolist())
                rebuilt.append(item)
        elements[:]=rebuilt
        for label,xx,field,style in [('cross_curb_left',mid[0]-width,'road_boundaries','solid'),
                                    ('cross_curb_right',mid[0]+width,'road_boundaries','solid'),
                                    ('cross_separator',mid[0],'lane_markings','dashed')]:
            pp=np.c_[np.full(761,xx),np.linspace(mid[1]-38,mid[1]+38,761)]
            for part,line in enumerate(pieces(LineString(pp),corridor)):
                if line.length<.5:continue
                xy=np.asarray(line.coords)
                add(label+f'_{part}',field,xy,road_station=np.linspace(junction_s,junction_s+.01,len(xy)),
                    confidence=.99,color='white',line_style=style)
        if not road.is_valid or not road.covers(LineString(gt)):raise ValueError('invalid junction union')
    return dict(kind=kind,seed=seed,parameters=dict(width_m=width,entry_lanes=n_in,exit_lanes=n_out,
         transition_start_m=begin,transition_length_m=length,angle_deg=float(angle*180/np.pi),
         physical_blank_span_m=[blank_start,blank_end] if added else [begin,begin+length]),
         topology=dict(entry_lane=entry,target_lane=exit_lane,slot_order='left_to_right',
         scope='two crossing physical roads with four arms' if kind.startswith('junction') else 'single connected road corridor'),
         road_polygon=list(road.exterior.coords),elements=elements,route_dense=route[start:].tolist()),gt

def guide_for(world,seed):
    rng=np.random.default_rng(seed);p=np.asarray(world['route_dense']);arc=stations(p)
    shift=float(rng.uniform(-.8,.8));bend=float(rng.uniform(-.9,.9));phase=float(rng.uniform(-3,3))
    # Along-route perturbation varies smoothly: start remains at the ego, the
    # far exit has only the bounded lateral bias and retains target identity.
    phase_profile=phase*np.sin(np.pi*np.clip(arc/90,0,1))**2
    shifted=at(p,np.clip(arc+phase_profile,0,arc[-1]))
    shifted[:,0]-=phase_profile
    deviation=shift*smooth(arc/25)+bend*np.sin(np.pi*np.clip(arc/85,0,1))**2
    curved=shifted+normal(shifted)*deviation[:,None]
    return sample_guide(curved),dict(lateral_shift_m=shift,local_bend_m=bend,phase_m=phase)

def observe(world,guide,nav,seed):
    rng=np.random.default_rng(seed)
    row=dict(navigation=nav,reference_line=guide,lane_markings=[],road_boundaries=[],stop_lines=[],crosswalks=[])
    events=[]
    for obj in world['elements']:
        field=obj['field'];p=np.asarray(obj['points'])
        base={k:copy.deepcopy(v) for k,v in obj.items() if k not in ('field','road_station_m')}
        if field in ('stop_lines','crosswalks'):
            # Rigid box fit error, never independently jitter polygon corners.
            if rng.random()<.08:events.append(dict(id=obj['id'],event='missing'));continue
            c=p.mean(0);ang=float(rng.normal(0,.015));r=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
            base['points']=((p-c)@r.T+c+rng.normal(0,.08,2)).tolist();row[field].append(base);continue
        total=stations(p)[-1]
        # Source-arc visibility spans, with independent endpoints. No XY FOV
        # clipping: sideways exits are allowed as far as longitudinal exits.
        road_s=np.asarray(obj['road_station_m']);source_s=stations(p)
        visible_start=float(rng.uniform(-15,-5));visible_end=float(rng.uniform(85,105))
        if road_s[-1]<visible_start or road_s[0]>visible_end:continue
        lo=float(np.interp(visible_start,road_s,source_s));hi=float(np.interp(visible_end,road_s,source_s))
        if hi-lo<2:continue
        if rng.random()<.08:events.append(dict(id=obj['id'],event='missing'));continue
        ss=np.linspace(lo,hi,max(16,int((hi-lo)/.25)));xy=at(p,ss);u=np.linspace(0,1,len(xy))
        affected=bool(rng.random()<.65)
        a,b,c=rng.uniform(-.12,.12),rng.uniform(-.4,.4),rng.uniform(-.6,.6)
        if not affected:a=b=c=0.
        xy+=normal(xy)*(a+b*(2*u-1)+c*np.sin(np.pi*u)**2)[:,None]
        keep=np.ones(len(xy),bool);gap=None
        if hi-lo>12 and rng.random()<.3:
            g=float(rng.uniform(.2,.65));h=g+float(rng.uniform(.05,.13));keep[(u>g)&(u<h)]=False;gap=[g,h]
        runs=np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2)
        for k,(start,end) in enumerate(runs):
            if end-start<3:continue
            fragment=copy.deepcopy(base);fragment.update(id=obj['id']+f'_part{k}',source_id=obj['id'],points=xy[start:end].tolist())
            row[field].append(fragment)
        events.append(dict(id=obj['id'],event='observed',source_arc_m=[lo,hi],deformed=affected,shift_m=float(a),tilt_m=float(b),bend_m=float(c),gap_fraction=gap))
    return row,events

def clean_row(world,guide,nav):
    row=dict(navigation=nav,reference_line=guide,lane_markings=[],road_boundaries=[],stop_lines=[],crosswalks=[])
    for obj in world['elements']:
        base={k:copy.deepcopy(v) for k,v in obj.items() if k not in ('field','road_station_m')};p=np.asarray(base['points'])
        # Plot physical truth only within the same source-arc preview horizon;
        # complete physical elements remain in world.json.
        if obj['field'] not in ('stop_lines','crosswalks'):
            rs=np.asarray(obj['road_station_m']);base['points']=p[(rs>=-15)&(rs<=105)].tolist()
            if len(base['points'])<2:continue
        row[obj['field']].append(base)
    return row

def build(output,seed):
    output.mkdir(parents=True,exist_ok=False);catalog=[];cards=[]
    for i,(kind,title,nav) in enumerate(KINDS):
        # Addition cases share exactly the same physical World seed; only the
        # selected legal route differs. All seeds are deterministic, no selection.
        ws=seed+3 if kind.startswith('addition') else seed+i
        world,gt=make_world(kind,ws);case=output/f'{i+1:02d}';case.mkdir();write(case/'world.json',world)
        guide,params=guide_for(world,seed+100+i);truth=clean_row(world,guide,nav)
        panels=[('物理道路 / 固定目标 GT',truth,gt)];checks={}
        for j in range(2):
            row,events=observe(world,guide,nav,seed+200+i*2+j);row['id']=f'physical_{i+1:02d}_obs{j}'
            checks[str(j)]=check(row,gt);write(case/f'input_{j}.json',row);write(case/f'events_{j}.json',events)
            panels.append((f'同 World / 同 Guide / 感知 {j+1}',row,gt))
        guide2,params2=guide_for(world,seed+300+i)
        counter,ev=observe(world,guide2,nav,seed+200+i*2)
        assert all(counter[f]==panels[1][1][f] for f in ('lane_markings','road_boundaries','stop_lines','crosswalks'))
        counter['id']=f'physical_{i+1:02d}_guide2';checks['guide2']=check(counter,gt)
        write(case/'input_guide2.json',counter);panels.append(('同 World / 同感知 / Guide 2',counter,gt))
        write(case/'reference.json',dict(gt_path=gt.tolist(),target_lane=world['topology']['target_lane']))
        write(case/'annotation.json',dict(title=title,world_seed=ws,guide_parameters=[params,params2],validation=checks,
              review_only=True,limitations=['Junction uses two intersecting roads; only one navigation connection is labeled per World.',
              'Noise probabilities are uncalibrated review assumptions.','Centerline containment only; no vehicle swept-volume guarantee.']))
        plot(panels,case/'comparison.png');catalog.append(dict(title=title,kind=kind,folder=case.name,checks=checks))
        cards.append(f'<section><h2>{i+1:02d} {title}</h2><a href="{case.name}/comparison.png"><img src="{case.name}/comparison.png"></a><p><a href="{case.name}/world.json">物理参数 / 连接</a> · <a href="{case.name}/annotation.json">Guide 参数 / 校验</a></p></section>')
        print(title,'OK',flush=True)
    write(output/'manifest.json',dict(seed=seed,status='review_only',inputs=21,world_families=5,cases=catalog,
          handdrawn_coordinates_used=False,additional_xy_fov_crop=False,training_started=False))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>独立物理道路小样本</title><style>body{font:16px sans-serif;margin:24px;background:#f4f6fa}section{padding:16px;background:white;margin:24px 0}img{width:100%}</style><h1>物理道路 → 固定目标 → Guide / 感知</h1><p>绿色是合成目标 GT，橙色是 Guide；没有模型预测。所有道路独立参数生成，不读取手绘坐标。每类两份独立感知及一个固定感知改变 Guide 的对照。路口含主连接道路及横向道路的物理并集；当前每个 World 只标注一条目标连接。</p>'+''.join(cards))
    return catalog

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=91109)
    a=p.parse_args();build(a.output_dir,a.seed)
