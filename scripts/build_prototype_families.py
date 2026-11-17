"""Review-only families anchored to approved hand-drawn GT; never training data."""
from __future__ import annotations
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene_editor import curve_points, sample_guide
from scripts.build_handdrawn_prototype_review import FIELDS
from infer import prepare_sample, encode_input

SPECS = [('230037_043598','右转专用道'),('230357_297415','路口左转'),
         ('230623_690212','路口直行'),('230735_315154','增道右侧目标'),
         ('230912_753915','增道中间目标'),('231017_624037','增道左侧目标'),
         ('194543_685262','路口右转')]

def write(p, obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def stations(p):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]

def at(p,s):
    a=stations(p)
    return np.column_stack([np.interp(s,a,p[:,k]) for k in range(2)])

def normal(p):
    t=np.gradient(p,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
    return np.c_[-t[:,1],t[:,0]]

def warp(p, amount):
    p=np.asarray(p,float).copy();x=p[:,0].copy()
    p[:,0]*=1.08
    p[:,1]+=amount*x*x/(40+np.abs(x))
    return p

def physical_hypothesis(row):
    # Smooth each supplied span separately. This is NOT reconstruction of truth:
    # neither missing sections nor lane connections are silently invented.
    result=copy.deepcopy(row)
    for field in ('lane_markings','road_boundaries'):
        for obj in result[field]:
            p=np.asarray(obj['points']);s=stations(p);u=s/max(s[-1],1e-9)
            degree=min(3,len(p)-1)
            q=np.column_stack([np.polynomial.polynomial.polyval(u,np.polynomial.polynomial.polyfit(u,p[:,k],degree)) for k in range(2)])
            obj['points']=q.tolist()
    return result

def perception(row,seed):
    rng=np.random.default_rng(seed);result=copy.deepcopy(row);events=[]
    for field in ('lane_markings','road_boundaries'):
        result[field]=[]
        for obj in row[field]:
            p=np.asarray(obj['points']);length=stations(p)[-1]
            event={'id':obj['id'],'field':field}
            if rng.random()<.10:
                events.append({**event,'event':'missing'});continue
            trim=rng.uniform(0,min(2.,length*.12),2)
            s=np.linspace(trim[0],length-trim[1],max(12,int(length/.25)))
            p=at(p,s);u=np.linspace(0,1,len(p));affected=rng.random()<.65
            shift=rng.uniform(-.12,.12) if affected else 0.
            tilt=rng.uniform(-.35,.35) if affected else 0.
            bend=rng.uniform(-.55,.55) if affected else 0.
            p+=normal(p)*(shift+tilt*(2*u-1)+bend*np.sin(np.pi*u)**2)[:,None]
            keep=np.ones(len(p),bool);gap=None
            if length>12 and rng.random()<.30:
                start=rng.uniform(.2,.65);end=start+rng.uniform(.05,.12)
                keep[(u>start)&(u<end)]=False;gap=[float(start),float(end)]
            runs=np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2)
            for j,(a,b) in enumerate(runs):
                if b-a<3:continue
                new=copy.deepcopy(obj);new['id']=obj['id']+f'_part{j}';new['points']=p[a:b].tolist()
                result[field].append(new)
            events.append({**event,'event':'observed','trim_m':trim.tolist(),'deformed':bool(affected),
                           'shift_m':float(shift),'tilt_m':float(tilt),'bend_m':float(bend),'gap_fraction':gap})
    return result,events

def check(row,gt):
    import torch
    encoded=encode_input(prepare_sample(row),32,32)
    tagged=encode_input(prepare_sample({**row,'gt_path':gt.tolist()}),32,32)
    for k in encoded:
        if not torch.isfinite(encoded[k]).all():raise ValueError('nonfinite encoding')
        torch.testing.assert_close(encoded[k],tagged[k],rtol=0,atol=0)
    count=sum(len(row[k]) for k in FIELDS)
    if int(encoded['polyline_mask'].sum())!=count:raise ValueError('token truncation')
    for label,p in [('GT',gt),('Guide',np.asarray(row['reference_line']))]:
        step=np.linalg.norm(np.diff(p,axis=0),axis=1)
        if p.shape!=(81,2) or not np.isfinite(p).all() or step.min()<.97 or step.max()>1.001:
            raise ValueError(f'{label}: bad arc sampling')
    if np.linalg.norm(gt[0])>1e-7:raise ValueError('GT start')
    return {'objects':count,'no_token_truncation':True,'gt_not_encoded':True,'additional_fov_crop':False}

def plot(panels,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    fig,axes=plt.subplots(1,len(panels),figsize=(6*len(panels),7),layout='constrained')
    points=[]
    for _,row,gt in panels:
        points.extend([np.asarray(row['reference_line']),gt])
        points.extend(np.asarray(o['points']) for field in FIELDS for o in row[field])
    allp=np.concatenate(points)
    for ax,(title,row,gt) in zip(axes,panels):
        for field in FIELDS:
            for obj in row[field]:
                p=np.asarray(obj['points'])
                if field in ('crosswalks','stop_lines'):p=np.r_[p,p[:1]]
                color={'lane_markings':'#387de0','road_boundaries':'#434d5b','stop_lines':'#dc5050','crosswalks':'#9673c9'}[field]
                ax.plot(-p[:,1],p[:,0],color=color,ls='--' if obj.get('line_style')=='dashed' else '-',lw=1.2)
        g=np.asarray(row['reference_line']);ax.plot(-g[:,1],g[:,0],color='#e79a16',ls='--',label='Guide')
        ax.plot(-gt[:,1],gt[:,0],color='#10945a',label='GT 意图参考')
        ax.scatter(0,0,marker='^',color='black');ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.set(xlim=(-allp[:,1].max()-4,-allp[:,1].min()+4),ylim=(min(-4,allp[:,0].min()-3),allp[:,0].max()+4),title=title,xlabel='右向 (-y), m',ylabel='前向 x, m')
        ax.legend(fontsize=8)
    fig.savefig(path,dpi=125);plt.close(fig)

def build(source,output,seed):
    output.mkdir(parents=True,exist_ok=False);catalog=[];cards=[]
    for i,(suffix,title) in enumerate(SPECS):
        folders=[p.parent for p in source.glob('*/input.json') if p.parent.name.endswith(suffix)]
        if len(folders)!=1:raise ValueError(f'{title}: expected source {suffix}')
        folder=folders[0];raw=json.loads((folder/'input.json').read_text());project=json.loads((folder/'scene.json').read_text())
        original=prepare_sample(raw);original.pop('gt_path',None)
        gt=np.asarray(raw['gt_path']);dense={e['kind']:np.asarray(curve_points(e)) for e in project['entities'] if e['kind'] in ('gt','guide')}
        case=output/f'{i+1:02d}';case.mkdir();events={};rows={};gts={}
        # One deterministic random geometry perturbation, applied jointly to all geometry.
        amount=float(np.random.default_rng(seed+i).uniform(-.065,.065))
        shape=copy.deepcopy(original)
        for field in FIELDS:
            for obj in shape[field]:obj['points']=warp(obj['points'],amount).tolist()
        shape['reference_line']=sample_guide(warp(dense['guide'],amount))
        shape_gt=np.asarray(sample_guide(warp(dense['gt'],amount),'GT'))
        rows['geometry']=shape;gts['geometry']=shape_gt
        # Only Guide changes; use dense source, retaining sufficient length.
        guide=copy.deepcopy(original);p=dense['guide'].copy();u=stations(p)/stations(p)[-1]
        delta=(.55 if i%2==0 else -.55)*np.sin(np.pi*np.minimum(u/.8,1)/2)**2
        p+=normal(p)*delta[:,None]
        # A very small longitudinal stretch ensures the modified curve spans 80m.
        # It is part of the documented Guide intervention, never applied to GT/BEV.
        if stations(p)[-1]<80:p*=80.01/stations(p)[-1]
        guide['reference_line']=sample_guide(p);rows['guide']=guide;gts['guide']=gt.copy()
        perceived,events['perception']=perception(original,seed+100+i)
        rows['perception']=perceived;gts['perception']=gt.copy()
        hypothesis=physical_hypothesis(original)
        write(case/'candidate_boundaries.json',{'status':'unapproved_smoothing_hypothesis_not_physical_truth','input':hypothesis,
              'limitations':['Per-span cubic smoothing of observations, not independent road reconstruction.',
              'Missing physical boundaries, topology and box truth are not reconstructed; no road safety claim.']})
        checks={}
        for kind,row in rows.items():
            row['id']=f'prototype_{i+1:02d}_{kind}'
            checks[kind]=check(row,gts[kind]);write(case/f'{kind}_input.json',row)
            write(case/f'{kind}_reference.json',{'gt_path':gts[kind].tolist(),'status':'user_intent_reference' if kind!='geometry' else 'jointly_warped_user_intent_requires_review'})
        assert all(rows['guide'][f]==original[f] for f in FIELDS)
        assert rows['perception']['reference_line']==original['reference_line']
        assert rows['perception']['navigation']==original['navigation']
        write(case/'original_input.json',raw)
        write(case/'annotation.json',{'title':title,'source':str(folder),'source_sha256':hashlib.sha256((folder/'input.json').read_bytes()).hexdigest(),
              'seed':seed+100+i,'geometry':{'x_scale':1.08,'lateral_warp':amount},'events':events,'validation':checks,
              'status':'review_only_not_training_data','limitations':['No independently confirmed physical World yet.',
              'Perception is perturbed around original observed fragments, not calibrated sensor simulation.',
              'Geometry preview warps observed fragments and GT jointly; it does not validate full-road topology.',
              'Guide target identity remains a visual review item, not automatically proven.']})
        plot([('原始感知 / 已确认 GT',original,gt),('候选平顺边界（待审，非真值）',hypothesis,gt),
              ('道路形态变化 / GT 同步变化',rows['geometry'],gts['geometry']),
              ('仅 Guide 改变',rows['guide'],gt),('仅感知改变',rows['perception'],gt)],case/'comparison.png')
        for kind,label in [('geometry','形态变化'),('guide','Guide 变化'),('perception','感知变化')]:
            plot([('原始感知 / 已确认 GT',original,gt),(label,rows[kind],gts[kind])],case/f'{kind}.png')
        item={'title':title,'folder':case.name,'source':folder.name,'validation':checks};catalog.append(item)
        cards.append(f'<section><h2>{html.escape(title)}</h2><a href="{case.name}/comparison.png"><img src="{case.name}/comparison.png"></a><p><a href="{case.name}/geometry.png">单独看形态</a> · <a href="{case.name}/guide.png">单独看 Guide</a> · <a href="{case.name}/perception.png">单独看感知</a> · <a href="{case.name}/annotation.json">参数 / 误差事件 / 限制</a></p><p>请分别评价：形态是否合理；Guide 是否仍指向同一目标；感知误差是否常见、偶尔有或不合理。</p></section>')
        print(title,'OK',flush=True)
    write(output/'manifest.json',{'status':'review_only_not_training_data','seed':seed,'generated_inputs':21,'cases':catalog,'model_inference':False,'additional_fov_crop':False})
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>原型家族第一轮审核</title><style>body{font:16px sans-serif;margin:24px;background:#f4f6fa}section{background:white;padding:16px;margin:24px 0}img{width:100%}</style><h1>七类原型 × 三组变化（21 个场景）</h1><p>绿色为人工意图参考，橙色为 Guide，没有模型预测。候选平顺边界仅为审核假设，不是从感知恢复出的物理真值。原始存档保留；无额外 FOV 裁剪，未训练。</p>'+''.join(cards))
    return catalog

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'outputs/scene_editor')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=1109)
    args=parser.parse_args();build(args.source,args.output_dir,args.seed)
