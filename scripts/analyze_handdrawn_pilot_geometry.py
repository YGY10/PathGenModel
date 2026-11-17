"""Saved prediction diagnostic: lane-band position vs lateral/along-route errors.
No training or inference. Observed lines are reference bands, not physical truth.
"""
from __future__ import annotations
import argparse,json,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scene_editor import curve_points
from scripts.build_prototype_families import stations,at,write
from scripts.build_pose_observation_preview import world_from_local


def crossings(p,q,t):
    p=np.asarray(p);f=(p-q)@t;n=np.array([-t[1],t[0]]);result=[]
    for j in np.where(f[:-1]*f[1:]<=0)[0]:
        if abs(f[j]-f[j+1])<1e-10:continue
        alpha=f[j]/(f[j]-f[j+1]);value=float((p[j]+alpha*(p[j+1]-p[j])-q)@n)
        if not any(abs(value-v)<1e-6 for v in result):result.append(value)
    return result


def indexed_errors(pred,rows):
    result=[]
    for p,r in zip(pred,rows):
        gt=np.asarray(r['gt_path']);valid=np.array(r['gt_valid_mask'],bool);valid[0]=False
        t=np.gradient(gt,axis=0);t/=np.linalg.norm(t,axis=1)[:,None];n=np.c_[-t[:,1],t[:,0]];diff=p-gt
        lat=(diff*n).sum(1);lon=(diff*t).sum(1);distance=np.linalg.norm(diff,axis=1)
        stats=dict(ade_m=float(distance[valid].mean()),mean_abs_lateral_m=float(abs(lat[valid]).mean()),
                   mean_abs_longitudinal_m=float(abs(lon[valid]).mean()))
        for name,lo,hi in [('near',1,21),('mid',21,41),('far',41,81)]:
            mask=valid.copy();mask[:lo]=False;mask[hi:]=False
            stats[name+'_lateral_m']=float(abs(lat[mask]).mean());stats[name+'_longitudinal_m']=float(abs(lon[mask]).mean())
        result.append(stats)
    return result


def build(run,output):
    output.mkdir(parents=True,exist_ok=False);cfg=json.loads((run/'config.json').read_text());splits={k:[json.loads(l) for l in Path(cfg[k+'_path']).read_text().splitlines()] for k in ['train','val']}
    src=ROOT/'outputs/scene_editor/20261108_194543_685262';raw=json.loads((src/'input.json').read_text());scene=json.loads((src/'scene.json').read_text())
    gt=np.array(curve_points(next(e for e in scene['entities'] if e['kind']=='gt')))
    band={o['id']:np.array(o['points']) for o in raw['lane_markings']}
    data=Path(cfg['val_path']).parents[1]/'07';poses={d:json.loads((data/f'pose_{j}/annotation.json').read_text()) for d,j in [(-5,0),(0,1),(5,2),(10,3)]}
    definitions=[]
    for s in [40,45,50,55,60]:
        q=at(gt,[s])[0];t=at(gt,[s+.05])[0]-at(gt,[s-.05])[0];t/=np.linalg.norm(t)
        left=crossings(band['line_3'],q,t);right=crossings(band['line_1'],q,t)
        if len(left)!=1 or len(right)!=1 or not right[0]<0<left[0]:raise ValueError('Ambiguous observed target band')
        definitions.append(dict(station=s,q=q,t=t,left=left[0],right=right[0]))
    summary={};csvrows=[];predictions={}
    for model in ['baseline','best','last']:
        arrays=np.load(run/f'{model}_predictions.npz');predictions[model]=arrays['val'];summary[model]={}
        for split,rows in splits.items():
            indexed=indexed_errors(arrays[split],rows)
            summary[model][split]={'overall':{k:float(np.mean([r[k] for r in indexed])) for k in indexed[0]}}
            if split=='train':
                summary[model][split]['by_prototype']={pid:{k:float(np.mean([m[k] for m,r in zip(indexed,rows) if r['prototype_id']==pid])) for k in indexed[0]} for pid in sorted({r['prototype_id'] for r in rows})}
                continue
            bypose={}
            for d in [-5,0,5,10]:
                indices=[i for i,r in enumerate(rows) if r['pose_distance_m']==d];info=poses[d];records=[];guide_records=[]
                for i in indices:
                    pred=world_from_local(arrays['val'][i],np.array(info['position_world']),info['yaw_rad'])
                    guide=world_from_local(rows[i]['reference_line'],np.array(info['position_world']),info['yaw_rad'])
                    for definition in definitions:
                        q,t=definition['q'],definition['t'];hit=crossings(pred,q,t);ghit=crossings(guide,q,t)
                        if len(ghit)==1:guide_records.append(ghit[0])
                        if len(hit)!=1:records.append(dict(ambiguous=True));continue
                        l=hit[0];right=definition['right'];left=definition['left']
                        status='inside_reference_target_band' if right<=l<=left else ('right_of_outer_line' if l<right else 'left_of_target_band')
                        records.append(dict(ambiguous=False,lateral=l,status=status))
                        csvrows.append(dict(model=model,pose=d,id=rows[i]['id'],world_station_m=definition['station'],pred_lateral_m=l,
                            guide_lateral_m=ghit[0] if len(ghit)==1 else None,left_reference_m=left,right_reference_m=right,status=status))
                clear=[r for r in records if not r['ambiguous']]
                stats={k:float(np.mean([indexed[i][k] for i in indices])) for k in indexed[0]}
                stats.update(exit_cross_sections=len(clear),ambiguous_cross_sections=len(records)-len(clear),
                    exit_abs_lateral_m=float(np.mean([abs(r['lateral']) for r in clear])),exit_signed_lateral_m=float(np.mean([r['lateral'] for r in clear])),
                    exit_guide_abs_lateral_m=float(np.mean(abs(np.array(guide_records)))),
                    exit_reference_band_counts={key:sum(r['status']==key for r in clear) for key in ['inside_reference_target_band','right_of_outer_line','left_of_target_band']})
                bypose[str(d)]=stats
            summary[model][split]['by_pose']=bypose
    summary['method']=dict(target='User-confirmed GT; target observed band line_3 left, line_1 right, GT world stations40/45/50/55/60m.',
        lateral='Cross-section along local GT normal. Positive left, negative right; all poses evaluated at same physical stations.',
        limits=['Observed band is not physical drivable-area truth; this is not vehicle footprint safety classification.',
                'No independent target lane ID logits; classification evaluates output geometry, not internal intent.',
                'Indexed longitudinal error includes arclength point correspondence; cannot be interpreted as pure path-shape error.',
                'Only one held-out prototype.'])
    write(output/'summary.json',summary)
    with (output/'exit_cross_sections.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    # Fixed-world station curves separate geometric drift from arclength indexing.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    fig,axes=plt.subplots(1,4,figsize=(19,5),layout='constrained')
    for ax,d in zip(axes,[-5,0,5,10]):
        x=[r['station'] for r in definitions];ax.fill_between(x,[r['right'] for r in definitions],[r['left'] for r in definitions],color='#dceee4',alpha=.7,label='给定目标道路带')
        ax.axhline(0,color='#188b55',lw=1.5,label='GT')
        for model,c in [('baseline','#8e72b5'),('best','#3385bb'),('last','#da515a')]:
            records=[r for r in csvrows if r['model']==model and r['pose']==d]
            means=[np.mean([r['pred_lateral_m'] for r in records if r['world_station_m']==s]) for s in x]
            ax.plot(x,means,c=c,marker='o',label=model)
        records=[r for r in csvrows if r['model']=='baseline' and r['pose']==d]
        ax.plot(x,[np.mean([r['guide_lateral_m'] for r in records if r['world_station_m']==s]) for s in x],c='#db9c1c',ls='--',label='Guide')
        ax.set(title=f'07 自车{d:+}m / 20Guide平均',xlabel='原始世界GT站位 / m',ylabel='相对GT横向偏差 / m',ylim=(-2.8,2.2));ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=6);fig.savefig(output/'exit_lateral_by_pose.png',dpi=150);plt.close(fig)
    text='# 几何诊断\n\n同一世界GT40–60m的五个法向横截面，每个pose20Guide，共100个截面。右界line_1、左界line_3均来自原始观测，不是物理真值。\n\n| 模型 | pose | 出口平均绝对横偏m | 目标带内/右界外/左界外 | 全程沿程误差m |\n|---|---:|---:|---|---:|\n'
    for model in ['baseline','best','last']:
        for d in [-5,0,5,10]:
            a=summary[model]['val']['by_pose'][str(d)];c=a['exit_reference_band_counts']
            text+=f'|{model}|{d:+}|{a["exit_abs_lateral_m"]:.3f}|{c["inside_reference_target_band"]}/{c["right_of_outer_line"]}/{c["left_of_target_band"]}|{a["mean_abs_longitudinal_m"]:.3f}|\n'
    text+='\n范围限制和完整分组见summary.json；GT是人工意图参考，观测边界带不是车身安全保证。\n'
    (output/'findings.md').write_text(text)
    print(text)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'outputs/training_handdrawn_pose_pilot_v1');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.run,a.output_dir)
