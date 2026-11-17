"""One hand-drawn right-turn scene, four ego poses, correlated visibility hypotheses.
No learned world model, no ground-truth recovery; extensions are labeled assumptions.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import LineString,Point,box
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scene_editor import curve_points
from infer import prepare_sample,encode_input
from scripts.build_prototype_families import stations,at,normal,write

POSES=(-5.,0.,5.,10.)
FIELDS=('lane_markings','road_boundaries','stop_lines','crosswalks')

def unit(v):
    return np.asarray(v)/np.linalg.norm(v)

def extend(p,back,front,align_back=None):
    """Keep all observed points; label source station outside [0,length] inferred."""
    p=np.asarray(p,float);length=stations(p)[-1]
    if align_back is None:align_back=unit(p[1]-p[0])
    initial=unit(p[1]-p[0]);terminal=unit(p[-1]-p[-2])
    samples=[];current=p[0].copy()
    for d in np.arange(.1,back+.001,.1):
        blend=min(d/6,1.);direction=unit((1-blend)*initial+blend*align_back)
        current=current-.1*direction;samples.append(current.copy())
    before=np.asarray(samples[::-1]).reshape(-1,2)
    after=p[-1]+np.arange(.1,front+.001,.1)[:,None]*terminal
    return np.r_[before,p,after],float(stations(np.r_[before,p])[len(before)])

def extend_lane_entry(p,back,front,tangent,lateral_offset,transition=3.):
    """Joint upstream lane model: standard-width parallel boundaries around GT.

    Only inferred points change. Quintic Hermite interpolation preserves the
    supplied endpoint and tangent; original observed points remain untouched.
    """
    tangent=unit(tangent);n=np.array([-tangent[1],tangent[0]])
    p=np.asarray(p,float);a=float(p[0]@tangent);b=float(p[0]@n)
    v=unit(p[1]-p[0]);slope=float(v@n)/float(v@tangent)
    distance=np.arange(back,0,-.1);z=np.clip(distance/transition,0,1)
    h00=1-10*z**3+15*z**4-6*z**5
    h01=10*z**3-15*z**4+6*z**5
    h10=z-6*z**3+8*z**4-3*z**5
    offset=h00*b+h01*lateral_offset-h10*transition*slope
    before=(a-distance)[:,None]*tangent+offset[:,None]*n
    terminal=unit(p[-1]-p[-2])
    after=p[-1]+np.arange(.1,front+.001,.1)[:,None]*terminal
    result=np.r_[before,p,after]
    return result,float(stations(result)[len(before)])


def local(p,position,yaw):
    p=np.asarray(p);r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    return (p-position)@r

def world_from_local(p,position,yaw):
    r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    return np.asarray(p)@r.T+position

def prepare(source):
    raw=json.loads((source/'input.json').read_text());scene=json.loads((source/'scene.json').read_text())
    dense={e['kind']:np.asarray(curve_points(e)) for e in scene['entities'] if e['kind'] in ('gt','guide')}
    gt=dense['gt'];heading=np.arctan2(*(unit(gt[1]-gt[0])[::-1]))
    tangent=unit(gt[1]-gt[0]);gt_ext,gt_origin=extend(gt,16,35,tangent)
    guide_ext,guide_origin=extend(dense['guide'],16,35,unit(dense['guide'][1]-dense['guide'][0]))
    definitions=[]
    for field in FIELDS:
        for obj in raw[field]:
            p=np.asarray(obj['points']);gtline=LineString(gt_ext)
            signed=np.array([gtline.project(Point(v))-gt_origin for v in (p[0],p[-1])])
            if signed[0]>signed[-1]:p=p[::-1]
            finite_end=obj['id'] in ('line_2','line_3')
            back=0 if obj['id']=='line_5' else 16
            front=0 if finite_end else (45 if field=='road_boundaries' else 20)
            # A single 3.5m upstream target lane and adjacent parallel lanes,
            # rather than unrelated backward tangents that squeeze the ego.
            upstream_offsets={'line_1':-1.75,'line_2':1.75,'line_3':5.25,'line_4':8.75}
            if obj['id'] in upstream_offsets:
                extended,origin=extend_lane_entry(p,back,front,tangent,upstream_offsets[obj['id']])
            else:
                extended,origin=extend(p,back,front,tangent)
            definitions.append(dict(field=field,original=copy.deepcopy(obj),points=p,extended=extended,
                origin=origin,length=stations(p)[-1],finite_end=finite_end,back_extent_m=back,front_extent_m=front))
    return raw,dense,gt_ext,gt_origin,guide_ext,guide_origin,heading,definitions

def generate_frame(prepared,distance):
    raw,dense,gt_ext,gto,guide_ext,go,initial_heading,definitions=prepared
    global_gt_station=gto+distance
    position=at(gt_ext,[global_gt_station])[0]
    t=at(gt_ext,[global_gt_station+.05])[0]-at(gt_ext,[global_gt_station-.05])[0]
    # Original ego yaw is zero although the hand-drawn GT initially points -20deg.
    # Keep that initial yaw error constant, hence the zero-pose input stays exact.
    yaw=float(np.arctan2(t[1],t[0])-initial_heading)
    if distance==0:position=np.zeros(2);yaw=0.
    target_world=at(gt_ext,global_gt_station+np.arange(81))
    guide_line=LineString(guide_ext)
    anchor=guide_line.project(Point(position))-guide_line.project(Point([0,0]))+go
    guide_world=at(guide_ext,anchor+np.arange(81))
    row=copy.deepcopy(raw);row['id']=f'pose_{distance:+.0f}m';row['gt_path']=local(target_world,position,yaw).tolist();row['reference_line']=local(guide_world,position,yaw).tolist()
    if distance==0:
        row['gt_path']=copy.deepcopy(raw['gt_path']);row['reference_line']=copy.deepcopy(raw['reference_line'])
        target_world=np.asarray(row['gt_path']);guide_world=np.asarray(row['reference_line'])
    gtline=LineString(gt_ext);events=[];fragments=[]
    if distance!=0:
        for f in FIELDS:row[f]=[]
    for definition in definitions:
        obj=definition['original'];p=definition['extended'];length=definition['length'];origin=definition['origin']
        # Per-track visibility end anchored to the observed frame. Curb extends
        # 1.4m per meter of approach; long lane tracks 1.0m. Short merging tracks
        # have physical end hypotheses and are never continued through the merge.
        gain=1.4 if definition['field']=='road_boundaries' else 1.
        hi=origin+length+(0 if definition['finite_end'] else gain*distance)
        lo=max(0.,origin+min(0.,distance)-1.5*max(0.,-distance))
        hi=float(np.clip(hi,0,stations(p)[-1]));lo=float(np.clip(lo,0,hi))
        ss=np.linspace(lo,hi,max(2,int((hi-lo)/.15)+1));xy=at(p,ss)
        absolute=np.array([gtline.project(Point(v))-gto for v in xy])
        # Rear visibility is an along-route window, no lateral/FOV box. It is
        # explicitly part of the requested moving-ego observation simulation.
        keep=absolute>=distance-3.5
        if distance==0:
            xy=np.asarray(obj['points']);flags=np.zeros(len(xy),bool);runs=[(0,len(xy))]
        else:
            flags=(ss<origin-1e-6)|(ss>origin+length+1e-6)
            # Persistent smooth fitting bias: zero at A, smoothly correlated in d.
            bias=.05*np.sin(distance/12)*np.sin(np.pi*np.linspace(0,1,len(xy)))**2
            xy+=normal(xy)*bias[:,None]
            runs=np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2)
        pieces=[]
        for j,(a,b) in enumerate(runs):
            if b-a<2 or stations(xy[a:b])[-1]<.55:continue
            points_local=local(xy[a:b],position,yaw)
            new=copy.deepcopy(obj);new['points']=points_local.tolist()
            if distance!=0:
                new.update(id=obj['id']+f'_part{j}',source_id=obj['id']);row[definition['field']].append(new)
            fragments.append(dict(source_id=obj['id'],field=definition['field'],world_points=xy[a:b].tolist(),
                                  local_points=points_local.tolist(),inferred_mask=flags[a:b].tolist(),
                                  line_style=obj.get('line_style','solid')))
            pieces.append(dict(points=int(b-a),length_m=float(stations(xy[a:b])[-1]),
                               inferred_points=int(flags[a:b].sum())))
        events.append(dict(source_id=obj['id'],visible=bool(pieces),pieces=pieces,
             finite_physical_end_assumption=definition['finite_end'],
             visibility_end_gain=gain if not definition['finite_end'] else 0.,
             inference='continuation and visibility are hypotheses, original geometry is perceived, not physical truth'))
    return row,dict(distance_m=distance,position_world=position.tolist(),yaw_rad=yaw,
        yaw_convention='original yaw=0 preserved; initial GT heading offset kept constant',
        gt_inferred_mask=((distance+np.arange(81)<0)|(distance+np.arange(81)>stations(dense['gt'])[-1])).tolist(),
        guide_inferred_mask=((anchor+np.arange(81)<go)|(anchor+np.arange(81)>go+stations(dense['guide'])[-1])).tolist(),
        fragments=fragments,events=events)

def check_frame(row,info):
    import torch
    encoded=encode_input(prepare_sample(row),32,32)
    for key,value in encoded.items():
        if not torch.isfinite(value).all():raise ValueError('nonfinite '+key)
    count=sum(len(row[f]) for f in FIELDS)
    if count!=int(encoded['polyline_mask'].sum()):raise ValueError('token truncation')
    gt=np.asarray(row['gt_path']);guide=np.asarray(row['reference_line'])
    if np.linalg.norm(gt[0])>1e-6:raise ValueError('GT start not ego')
    for name,p in [('GT',gt),('Guide',guide)]:
        step=np.linalg.norm(np.diff(p,axis=0),axis=1)
        if p.shape!=(81,2) or step.min()<.97 or step.max()>1.001:raise ValueError('bad sampling '+name)
    for fragment in info['fragments']:
        np.testing.assert_allclose(world_from_local(fragment['local_points'],np.array(info['position_world']),info['yaw_rad']),fragment['world_points'],atol=1e-8)
    report=dict(objects=count,no_truncation=True,transform_roundtrip=True,gt_inferred_points=sum(info['gt_inferred_mask']))
    if info['distance_m']<0:
        boundaries={o.get('source_id',o['id']):LineString(o['points']) for o in row['lane_markings']}
        assumed_body=box(-2.25,-.9,2.25,.9)
        report['backward_entry_check']={
            'assumed_lane_width_m':3.5,'assumed_body_length_width_m':[4.5,1.8],
            'center_to_boundary_m':{k:float(boundaries[k].distance(Point(0,0))) for k in ('line_1','line_2')},
            'assumed_body_to_boundary_m':{k:float(boundaries[k].distance(assumed_body)) for k in ('line_1','line_2')},
            'assumed_body_crosses_boundary':any(boundaries[k].intersects(assumed_body) for k in ('line_1','line_2'))}
        if min(report['backward_entry_check']['center_to_boundary_m'].values())<1.5:
            raise ValueError('Backward lane squeezed around ego')
        if report['backward_entry_check']['assumed_body_crosses_boundary']:
            raise ValueError('Backward assumed vehicle body crosses line')
    return report

def trace(ax,p,inferred,color,style='-',label=None):
    p=np.asarray(p);flags=np.asarray(inferred,bool)
    # Classify edges, including both endpoint vertices, to avoid fake gaps at
    # the boundary between supplied geometry and inferred continuation.
    edges=flags[:-1]|flags[1:]
    for a,b in np.flatnonzero(np.diff(np.r_[False,~edges,False])).reshape(-1,2):
        ax.plot(-p[a:b+1,1],p[a:b+1,0],c=color,lw=1.5,ls=style,label=label);label=None
    for a,b in np.flatnonzero(np.diff(np.r_[False,edges,False])).reshape(-1,2):
        ax.plot(-p[a:b+1,1],p[a:b+1,0],c='#c64ca2' if color not in ('#11975c','#e29815') else color,lw=1.8,ls=':')


def render(output,prepared,frames):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    handles=[Line2D([],[],c='#3c80da',label='延续原观测片段'),Line2D([],[],c='#c64ca2',ls=':',label='推测新增/延长片段'),Line2D([],[],c='#11975c',label='GT（点线部分为延伸假设）'),Line2D([],[],c='#e29815',label='Guide')]
    def draw(ax,row,info):
        for fragment in info['fragments']:
            color={'lane_markings':'#3c80da','road_boundaries':'#465366','stop_lines':'#d34d50','crosswalks':'#8863bd'}[fragment['field']]
            trace(ax,fragment['local_points'],fragment['inferred_mask'],color,'--' if fragment['line_style']=='dashed' else '-')
        trace(ax,row['gt_path'],info['gt_inferred_mask'],'#11975c')
        trace(ax,row['reference_line'],info['guide_inferred_mask'],'#e29815','--')
        ax.scatter(0,0,c='black',marker='^',s=30)
        if info['distance_m']<0:
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((-.9,-2.25),1.8,4.5,fill=False,edgecolor='#303b48',lw=1.5,zorder=8))
        ax.grid(alpha=.15);ax.set_aspect('equal')
        visible=[e['source_id'] for e in info['events'] if e['visible']]
        ax.set(title=f'自车 {info["distance_m"]:+.0f}m · {len(visible)} 个可见源片段',xlabel='右向 (-ego y), m',ylabel='前向 ego x, m')
    allp=np.concatenate([np.asarray(f['local_points']) for _,i in frames for f in i['fragments']])
    limits=dict(xlim=(-allp[:,1].max()-3,-allp[:,1].min()+3),ylim=(min(-10,allp[:,0].min()-2),allp[:,0].max()+3))
    fig,axes=plt.subplots(1,4,figsize=(22,8),layout='constrained')
    for ax,(row,info) in zip(axes,frames):draw(ax,row,info);ax.set(**limits)
    fig.legend(handles=handles,loc='outside lower center',ncol=4);fig.suptitle('沿同一 GT 移动自车：世界道路不动，片段可见性及拟合误差连续变化')
    fig.savefig(output/'comparison.png',dpi=135);plt.close(fig)
    for k,(row,info) in enumerate(frames):
        fig,axes=plt.subplots(1,2,figsize=(13,8),layout='constrained')
        for ax in axes:draw(ax,row,info)
        axes[0].set(**limits);axes[1].set(xlim=(-16,22),ylim=(-8,32),title=f'{info["distance_m"]:+.0f}m 近处细节（0–30m）')
        if info['distance_m']<0:
            axes[1].set(xlim=(-7,7),ylim=(-7,12),title='后退5m：入口细节 / 示意车身4.5×1.8m')
        fig.legend(handles=handles,loc='outside lower center',ncol=2);fig.savefig(output/f'pose_{k}/preview.png',dpi=135);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,10),layout='constrained')
    for d in prepared[-1]:
        p=d['points'];ax.plot(-p[:,1],p[:,0],c='#aab2bd',lw=1)
    p=prepared[2];ax.plot(-p[:,1],p[:,0],c='#11975c',lw=1.5,label='扩展路线（含推测）')
    colors=['#8a4fbd','#303a48','#e79515','#d04454']
    for (_,info),color in zip(frames,colors):
        x,y=info['position_world'];yaw=info['yaw_rad'];ax.scatter(-y,x,c=color,s=45)
        ax.arrow(-y,x,-np.sin(yaw)*3,np.cos(yaw)*3,color=color,width=.08,length_includes_head=True)
        ax.annotate(f'{info["distance_m"]:+.0f}m',(-y,x),xytext=(8,1),textcoords='offset points',color=color)
    ax.set(xlim=(-18,85),ylim=(-15,100),title='固定世界坐标：四个自车位置，灰色为原观测',xlabel='右向 (-world y), m',ylabel='前向 world x, m');ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'world.png',dpi=145);plt.close(fig)

def build(source,output):
    prepared=prepare(source);output.mkdir(parents=True,exist_ok=False);frames=[];reports=[]
    for k,d in enumerate(POSES):
        row,info=generate_frame(prepared,d);info['validation']=check_frame(row,info)
        folder=output/f'pose_{k}';folder.mkdir();write(folder/'input.json',row);write(folder/'annotation.json',info)
        frames.append((row,info));reports.append(dict(folder=folder.name,distance_m=d,validation=info['validation'],events=info['events']))
        print(d,info['validation'],'invisible',[e['source_id'] for e in info['events'] if not e['visible']],flush=True)
    # The A pose is an exact source observation, without coordinates being recentered.
    for field in FIELDS+('gt_path','reference_line','navigation'):
        assert frames[1][0][field]==prepared[0][field]
    render(output,prepared,frames)
    write(output/'manifest.json',dict(status='review_only_pose_visibility_hypotheses',source=str(source),
        source_sha256=hashlib.sha256((source/'input.json').read_bytes()).hexdigest(),poses=reports,
        assumptions=['Original pose input preserved exactly except id.',
          'Short line_2/line_3 are treated as physical merging stubs and vanish behind ego.',
          'curb_1 continuation is inferred, not verified physical truth; visibility grows smoothly on approach.',
          'GT and Guide behind and beyond supplied curves use tangent continuation.',
          'No new road branch or lane is invented; newly appearing fragments are inferred continuations.',
          'Backward line_1..4 share inferred parallel entry lanes: target width 3.5m, centered on backward GT, 3m smooth joins preserving supplied endpoints/tangents.',
          'Preserves original ego-to-GT yaw offset; does not silently rotate the zero-pose frame.',
          'No lateral XY FOV crop; 3.5m along-route rear observation bound.',
          'No true occlusion/depth inference from a single vector frame.'],training_started=False,model_inference=False))
    cards=''.join(f'<h2>自车 {d:+.0f}m</h2><a href="pose_{k}/preview.png"><img src="pose_{k}/preview.png"></a><p><a href="pose_{k}/input.json">模型输入</a> · <a href="pose_{k}/annotation.json">片段变化与假设</a></p>' for k,d in enumerate(POSES))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>右转专用道：位置变化审核</title><style>body{font:16px sans-serif;background:#f3f5f9;max-width:1500px;margin:24px auto}img{width:100%;background:white}button{padding:10px;margin:8px}</style><h1>后退5m / 原位 / 前进5m / 前进10m</h1><p>蓝/灰为原观测的延续，紫色点线为推测新增或延长片段；绿色GT、橙色Guide中的点线段也是延伸假设，没有模型预测。原位输入逐字段保留。固定初始GT航向偏差，非强制把每帧GT切线当车头。</p><a href="world.png"><img src="world.png"></a><a href="comparison.png"><img src="comparison.png"></a><h2>切换自车视角</h2><button id="play">播放 / 暂停</button><input id="slider" type="range" min="0" max="3" value="1"><span id="label">0m</span><img id="frame" src="pose_1/preview.png">'+cards+'<script>let index=1,timer=null;const slider=document.querySelector("#slider"),frame=document.querySelector("#frame"),label=document.querySelector("#label");function show(n){index=n;slider.value=n;frame.src=`pose_${n}/preview.png`;label.textContent=["-5m","0m","+5m","+10m"][n]}slider.oninput=()=>show(+slider.value);document.querySelector("#play").onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>show((index+1)%4),1400)}</script>')
    return frames

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT/'outputs/scene_editor/20261107_230037_043598');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.source,a.output_dir)
