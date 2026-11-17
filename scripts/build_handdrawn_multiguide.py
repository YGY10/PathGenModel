"""Fixed hand-drawn BEV/GT/nav with 20 local Guide variants per prototype.
Review-only candidates: a small geometric envelope is not a lane identity proof.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scene_editor import curve_points,sample_guide
from infer import prepare_sample,encode_input
from scripts.build_prototype_families import SPECS,stations,normal,at,write

PROFILES=('plateau','early_bend','late_bend','s_curve')
LABELS=('中段平顺偏移','前段局部弯曲','后段局部弯曲','平顺 S 形')
AMPLITUDES=(-.45,-.25,-.10,.20,.40)

def smooth(t):
    t=np.clip(t,0,1);return t**3*(10-15*t+6*t*t)

def deform(dense,profile,amplitude):
    dense=np.asarray(dense,float)
    # Uniform stations avoid dependence on the density of Bezier control sampling.
    length=stations(dense)[-1]
    if length<80-1e-6:raise ValueError('Original Guide has less than 80m; no extrapolation')
    s=np.linspace(0,length,max(802,int(length/.1)+1));p=at(dense,s)
    envelope=smooth(s/8)*(1-smooth((s-48)/12))
    if profile=='plateau':weight=envelope
    elif profile=='early_bend':weight=envelope*np.exp(-.5*((s-20)/9)**2)
    elif profile=='late_bend':weight=envelope*np.exp(-.5*((s-40)/8)**2)
    elif profile=='s_curve':weight=envelope*np.sin(2*np.pi*s/60)
    else:raise ValueError(profile)
    weight/=max(float(np.max(np.abs(weight))),1e-9)
    # Source geometry after 60m remains exactly the same; source start is fixed.
    result=p+normal(p)*(amplitude*weight)[:,None]
    sampled=np.asarray(sample_guide(result))
    return sampled,dict(profile=profile,amplitude_m=amplitude,source_length_m=float(length),
        deformed_length_m=float(stations(result)[-1]),support_source_arc_m=[0,60],
        max_local_normal_displacement_m=float(np.max(np.linalg.norm(result-p,axis=1))),
        guide_start_preserved=bool(np.array_equal(result[0],p[0])),source_exit_geometry_preserved=True)

def validate(raw,base,row,guide):
    import torch
    if set(raw)!=set(row):raise ValueError('Unexpected schema change')
    for key in raw:
        if key not in ('reference_line','id') and row[key]!=raw[key]:raise ValueError('Modified fixed field '+key)
    encoded=encode_input(prepare_sample(row),32,32)
    changed=[]
    for key,value in encoded.items():
        if not torch.isfinite(value).all():raise ValueError('nonfinite '+key)
        if not torch.equal(value,base[key]):changed.append(key)
        if key!='guide':torch.testing.assert_close(value,base[key],rtol=0,atol=0)
    steps=np.linalg.norm(np.diff(guide,axis=0),axis=1)
    if guide.shape!=(81,2) or steps.min()<.97 or steps.max()>1.001:raise ValueError('Invalid Guide sampling')
    if not changed:raise ValueError('Unchanged candidate')
    return dict(changed_encoded_keys=changed,min_step_m=float(steps.min()),max_step_m=float(steps.max()))

def draw(raw,variants,title,destination,diagnostic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    base=prepare_sample(raw);gt=np.asarray(raw['gt_path']);original=np.asarray(base['reference_line'])
    context=[np.asarray(obj['points']) for field in ('lane_markings','road_boundaries','stop_lines','crosswalks') for obj in base[field]]
    extent=np.concatenate([gt,original]+context)
    fig,axes=plt.subplots(5,4,figsize=(18,23),layout='constrained')
    # Columns are profile, rows are amplitudes, enabling signed comparisons.
    for idx,(guide,params,_) in enumerate(variants):
        col=idx//5;row=idx%5;ax=axes[row,col]
        for field in ('lane_markings','road_boundaries','stop_lines','crosswalks'):
            for obj in base[field]:
                p=np.asarray(obj['points'])
                if field in ('stop_lines','crosswalks'):p=np.r_[p,p[:1]]
                ax.plot(-p[:,1],p[:,0],color='#929daa' if field=='lane_markings' else '#556070',alpha=.55,lw=.7,
                        ls='--' if obj.get('line_style')=='dashed' else '-')
        ax.plot(-original[:,1],original[:,0],color='#999999',lw=1,ls=':',label='原 Guide')
        ax.plot(-gt[:,1],gt[:,0],color='#15945a',lw=1.3,label='固定 GT')
        ax.plot(-guide[:,1],guide[:,0],color='#e58b12',lw=1.25,label='新 Guide')
        ax.scatter(0,0,c='black',marker='^',s=12)
        ax.set(xlim=(-extent[:,1].max()-3,-extent[:,1].min()+3),ylim=(min(-3,extent[:,0].min()-2),extent[:,0].max()+3),
               title=f'{idx+1:02d} {LABELS[col]} {params["amplitude_m"]:+.2f}m')
        ax.set_aspect('equal');ax.grid(alpha=.13);ax.tick_params(labelsize=7)
    fig.suptitle(title+'：20 个候选；正值沿原 Guide 左法向，GT/BEV/nav 固定',fontsize=14)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.savefig(destination,dpi=120);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for i,ax in enumerate(axes.flat):
        for guide,params,report in variants[i*5:(i+1)*5]:
            ax.plot(np.arange(81),np.linalg.norm(guide-original,axis=1),label=f'{params["amplitude_m"]:+.2f}m')
        ax.set(title=LABELS[i],xlabel='输出点对应弧长站位 / m',ylabel='相对原 Guide 的 XY 位移 / m');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('位移诊断：包含重采样带来的沿程对应变化，并非纯横向量')
    fig.savefig(diagnostic,dpi=130);plt.close(fig)

def build(source,output):
    # Resolve and validate all sources before creating output.
    sources=[]
    for suffix,title in SPECS:
        folders=[p.parent for p in source.glob('*/input.json') if p.parent.name.endswith(suffix)]
        if len(folders)!=1:raise ValueError('Expected unique source '+suffix)
        sources.append((folders[0],title))
    output.mkdir(parents=True,exist_ok=False);catalog=[];cards=[];jsonl=[]
    for i,(folder,title) in enumerate(sources):
        original_bytes=(folder/'input.json').read_bytes();raw=json.loads(original_bytes)
        project=json.loads((folder/'scene.json').read_text())
        entity=next(e for e in project['entities'] if e['kind']=='guide')
        dense=np.asarray(curve_points(entity));base=encode_input(prepare_sample(raw),32,32)
        case=output/f'{i+1:02d}';case.mkdir();(case/'original_input.json').write_bytes(original_bytes)
        variants=[];seen=set();reports=[]
        for profile in PROFILES:
            for amp in AMPLITUDES:
                guide,params=deform(dense,profile,amp)
                row=copy.deepcopy(raw);row['reference_line']=guide.tolist();row['id']=f'handdrawn_{i+1:02d}_guide_{len(variants)+1:02d}'
                report=validate(raw,base,row,guide)
                # Do not stretch the input to compensate for short curves, nor
                # allow a large endpoint shift to silently change exit intent.
                original=np.asarray(prepare_sample(raw)['reference_line'])
                endpoint_delta=float(np.linalg.norm(guide[-1]-original[-1]))
                if endpoint_delta>.20:raise ValueError('Exit station shifts over 0.20m; review recipe')
                key=np.round(guide,6).tobytes()
                if key in seen:raise ValueError('Duplicate Guide')
                seen.add(key);index=len(variants)+1
                report.update(exit_point_delta_m=endpoint_delta,
                    mean_point_displacement_m=float(np.linalg.norm(guide-original,axis=1).mean()),
                    max_point_displacement_m=float(np.linalg.norm(guide-original,axis=1).max()))
                write(case/f'guide_{index:02d}.json',row);jsonl.append(json.dumps(row,ensure_ascii=False,allow_nan=False))
                variants.append((guide,params,report));reports.append(dict(index=index,parameters=params,validation=report))
        draw(raw,variants,title,case/'contact_sheet.png',case/'displacement.png')
        annotation=dict(title=title,source=str(folder),source_sha256=hashlib.sha256(original_bytes).hexdigest(),
            status='review_only_fixed_target_candidates',target_status='user-confirmed GT fixed; lane identity requires visual review',
            additional_fov_crop=False,variants=reports,limitations=[
                'No independent physical lane corridor exists for these noisy observed fragments.',
                'The 0.45m envelope around the original Guide is not proof that every point lies in the target lane.',
                'Do not automatically train on candidates before visual approval.',
                'All variants of a source must share the same split; this batch has no train/val split.'])
        write(case/'annotation.json',annotation)
        if hashlib.sha256((folder/'input.json').read_bytes()).hexdigest()!=annotation['source_sha256']:raise ValueError('Source modified')
        catalog.append(dict(folder=case.name,title=title,source=folder.name,count=20))
        links=' · '.join(f'<a href="{case.name}/guide_{j:02d}.json">{j:02d}</a>' for j in range(1,21))
        cards.append(f'<section><h2>{i+1:02d} {html.escape(title)}</h2><p><a href="{case.name}/contact_sheet.png">打开20候选大图</a> · <a href="{case.name}/displacement.png">位移诊断</a> · <a href="{case.name}/annotation.json">参数 / 校验</a></p><a href="{case.name}/contact_sheet.png"><img loading="lazy" src="{case.name}/contact_sheet.png"></a><p>单例 JSON：{links}</p></section>')
        print(f'{i+1:02d} {title}: 20 candidates validated',flush=True)
    (output/'candidates.jsonl').write_text('\n'.join(jsonl)+'\n')
    write(output/'manifest.json',dict(status='review_only',candidate_count=len(jsonl),cases=catalog,
        fixed_fields='all fields except id and reference_line; all encoded tensors except guide',
        guide_profiles=list(PROFILES),amplitudes_m=list(AMPLITUDES),target_lane_membership_proven=False,training_started=False))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>七原型多 Guide 审核</title><style>body{font:16px sans-serif;max-width:1500px;margin:25px auto;background:#f3f5f8}section{background:white;padding:18px;margin:25px 0}img{width:100%}</style><h1>七原型 × 20 Guide：固定 GT / BEV / 导航</h1><p>绿色固定GT，橙色候选Guide，灰色点线原Guide。每列一种形变、每行一种幅度。仅前60m源曲线局部变化，出口源几何保持；不裁感知、不移动自车、不切换目标、不运行模型。当前是待审候选，局部幅度受限不等于已证明每点在车道内。</p>'+''.join(cards))
    return catalog

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT/'outputs/scene_editor');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.source,a.output_dir)
