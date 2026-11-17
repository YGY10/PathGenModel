"""Three checkpoints + controlled counterfactuals on one unseen manual scene.
No GT is invented. Both supplied exit lane bands are accepted by the user.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from shapely.geometry import LineString,Point
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from infer import prepare_sample,encode_input
from Model.pathgen_model_v1 import PathGenModel,ModelConfig
from scene_editor import curve_points
from scripts.build_handdrawn_multiguide import deform
from scripts.analyze_handdrawn_pilot_geometry import crossings
from scripts.build_prototype_families import write

FIELDS=('lane_markings','road_boundaries','stop_lines','crosswalks')

def smooth(x):
    x=np.clip(x,0,1);return x**3*(10-15*x+6*x*x)

def metrics(row,pred,probes,t,reference_lanes=None,reference_curbs=None):
    pred=np.asarray(pred);guide=np.asarray(row['reference_line']);step=np.linalg.norm(np.diff(pred,axis=0),axis=1)
    curb_objects=row['road_boundaries'] or reference_curbs or []
    curbs=[LineString(o['points']) for o in curb_objects]
    path=LineString(pred)
    exit_records=[]
    for q in probes:
        hits=crossings(pred,q,t);lines={o['id']:crossings(np.asarray(o['points']),q,t) for o in (row['lane_markings'] or reference_lanes or [])}
        status='unknown'
        if len(hits)==1 and all(len(lines.get(k,[]))==1 for k in ['line_1','line_2','line_3']):
            h=hits[0];v={k:a[0] for k,a in lines.items()}
            if min(v['line_2'],v['line_3'])<=h<=max(v['line_2'],v['line_3']):status='line_2_to_line_3'
            elif min(v['line_3'],v['line_1'])<=h<=max(v['line_3'],v['line_1']):status='line_3_to_line_1'
            else:status='outside_supplied_outer_markings'
        exit_records.append(dict(pred_lateral_m=hits[0] if len(hits)==1 else None,band=status,line_laterals=lines))
    angles=np.unwrap(np.arctan2(np.diff(pred,axis=0)[:,1],np.diff(pred,axis=0)[:,0]))
    return dict(mean_xy_correction_from_guide_m=float(np.linalg.norm(pred-guide,axis=1).mean()),
        predicted_centerline_crosses_observed_curbs=[o['id'] for o,c in zip(curb_objects,curbs) if path.intersects(c)],
        minimum_observed_curb_distance_m=min((path.distance(c) for c in curbs),default=None),
        first_points=pred[:5].tolist(),first_step_m=float(step[0]),min_step_m=float(step.min()),max_step_m=float(step.max()),
        max_adjacent_heading_change_deg=float(np.max(abs(np.diff(angles)))*180/np.pi),
        first_segment_heading_deg=float(angles[0]*180/np.pi),exit_sections=exit_records)


def build(source,result,output):
    torch.set_num_threads(1)
    rawbytes=(source/'input.json').read_bytes();raw=json.loads(rawbytes);scene=json.loads((source/'scene.json').read_text())
    saved=json.loads((result/'prediction.json').read_text());output.mkdir(parents=True,exist_ok=False)
    points=np.asarray(next(o for o in raw['lane_markings'] if o['id']=='line_3')['points'])
    if np.linalg.norm(points[0])>np.linalg.norm(points[-1]):points=points[::-1]
    t=points[-1]-points[0];t/=np.linalg.norm(t);n=np.array([-t[1],t[0]])
    probes=np.asarray(raw['reference_line'])[[35,45,55,65]]
    rows={'original':copy.deepcopy(raw)}
    for name,fields in [('empty_bev',FIELDS),('no_curbs',('road_boundaries',)),('no_lanes',('lane_markings',)),('no_crosswalk',('crosswalks',))]:
        row=copy.deepcopy(raw)
        for field in fields:row[field]=[]
        rows[name]=row
    for delta in [-3.,-1.,1.,3.]:
        row=copy.deepcopy(raw)
        for field in FIELDS:
            for obj in row[field]:
                p=np.array(obj['points']);w=smooth((np.linalg.norm(p,axis=1)-8)/22)
                obj['points']=(p+delta*w[:,None]*n).tolist()
        rows['road_shift_'+('minus' if delta<0 else 'plus')+str(int(abs(delta)))]=row
    guide_entity=next(e for e in scene['entities'] if e['kind']=='guide');dense=np.asarray(curve_points(guide_entity))
    for delta in [-.4,.4]:
        row=copy.deepcopy(raw);row['reference_line']=deform(dense,'plateau',delta)[0].tolist()
        rows['guide_shift_'+('minus04' if delta<0 else 'plus04')]=row
    for nav in ['straight','right']:
        row=copy.deepcopy(raw);row['navigation']=nav;rows['nav_'+nav]=row
    paths=dict(baseline=ROOT/'outputs/training_road_mixed_guide_aug_v1/best.pt',
        epoch1=ROOT/'outputs/training_handdrawn_replay_half_lr_v1/epoch_001.pt',
        epoch2=ROOT/'outputs/training_handdrawn_replay_half_lr_v1/best.pt')
    models={};results={};predictions={}
    for name,path in paths.items():
        saved_model=torch.load(path,map_location='cpu',weights_only=False)
        m=PathGenModel(ModelConfig(**saved_model['config']['model']));m.load_state_dict(saved_model['model']);m.eval();models[name]=m
        cases=rows if name=='epoch1' else {'original':rows['original']};results[name]={};predictions[name]={}
        for case,row in cases.items():
            encoded=encode_input(prepare_sample(row),32,32)
            with torch.inference_mode():pred=m.forward_batch({k:v.unsqueeze(0) for k,v in encoded.items()})[0].numpy()
            predictions[name][case]=pred;results[name][case]=metrics(row,pred,probes,t,raw['lane_markings'],raw['road_boundaries'])
            results[name][case]['source_case']=case
            case_dir=output/name/case;case_dir.mkdir(parents=True)
            write(case_dir/'input.json',row);write(case_dir/'prediction.json',dict(prediction=pred.tolist(),checkpoint=str(path)))
        print(name,'completed',len(cases),'cases',flush=True)
    original=predictions['epoch1']['original'];comparisons={}
    for name,pred in predictions['epoch1'].items():
        comp=dict(mean_prediction_change_m=float(np.linalg.norm(pred-original,axis=1).mean()),max_prediction_change_m=float(np.linalg.norm(pred-original,axis=1).max()))
        changes=[]
        for before,after in zip(results['epoch1']['original']['exit_sections'],results['epoch1'][name]['exit_sections']):
            if before['pred_lateral_m'] is not None and after['pred_lateral_m'] is not None:changes.append(after['pred_lateral_m']-before['pred_lateral_m'])
        comp['mean_exit_signed_response_m']=float(np.mean(changes)) if changes else None;comparisons[name]=comp
    replay_error=float(np.max(abs(original-np.array(saved['prediction']))))
    summary=dict(source=str(source),no_gt='No manual GT supplied; no ADE reported.',accepted_exit_bands=['line_2_to_line_3','line_3_to_line_1'],
        source_sha256=hashlib.sha256(rawbytes).hexdigest(),cpu_replay_max_coordinate_difference_m=replay_error,
        original_metrics=results,comparisons=comparisons,
        limitations=['Observed curbs/markings are perceived fragments, not physical truth.',
          'Only output centerline intersections checked; no reliable full-road or vehicle swept-volume label.',
          'Road shifts change all BEV coherently, fixed Guide/nav; changed road is a synthetic intervention.',
          'One case and local interventions cannot establish general driving competence.'])
    write(output/'summary.json',summary)
    assert hashlib.sha256((source/'input.json').read_bytes()).hexdigest()==summary['source_sha256']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    def draw(ax,row):
        for field in FIELDS:
            for obj in row[field]:
                p=np.asarray(obj['points']);p=np.r_[p,p[:1]] if field in ('stop_lines','crosswalks') else p
                ax.plot(-p[:,1],p[:,0],c={'lane_markings':'#9ba7b5','road_boundaries':'#465464','stop_lines':'#cc5757','crosswalks':'#658fbc'}[field],lw=.9,ls='--' if obj.get('line_style')=='dashed' else '-')
        g=np.asarray(row['reference_line']);ax.plot(-g[:,1],g[:,0],c='#d79417',ls='--',label='Guide');ax.scatter(0,0,marker='^',c='black')
        ax.set_aspect('equal');ax.grid(alpha=.2)
    fig,axes=plt.subplots(1,3,figsize=(18,8),layout='constrained')
    for ax,name in zip(axes,paths):
        draw(ax,raw);p=predictions[name]['original'];ax.plot(-p[:,1],p[:,0],c='#d84a4a',lw=1.7,label=name);ax.set_title(name);ax.legend()
    fig.savefig(output/'models.png',dpi=140);plt.close(fig)
    chosen=['original','empty_bev','no_curbs','no_lanes','road_shift_minus1','road_shift_plus1','road_shift_minus3','road_shift_plus3','guide_shift_minus04','guide_shift_plus04']
    fig,axes=plt.subplots(2,5,figsize=(26,14),layout='constrained')
    for ax,name in zip(axes.flat,chosen):
        draw(ax,rows[name]);p=predictions['epoch1'][name];ax.plot(-p[:,1],p[:,0],c='#d84a4a',lw=1.7)
        ax.plot(-original[:,1],original[:,0],c='#6f78bd',ls=':',lw=1,label='原输出')
        ax.set_title(name+f' / Δ预测 {comparisons[name]["mean_prediction_change_m"]:.2f}m')
    fig.savefig(output/'counterfactuals.png',dpi=130);plt.close(fig)
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>新左转场景诊断</title><style>body{font:16px sans-serif;margin:24px}img{width:100%}</style><h1>两条出口道路带均允许 / 没有GT</h1><p>仅为模型响应诊断，红线模型、橙Guide、紫点线原模型输出；所有道路均是给定观测，不作真实道路安全结论。</p><a href="models.png"><img src="models.png"></a><a href="counterfactuals.png"><img src="counterfactuals.png"></a><a href="summary.json">完整指标</a>')
    print('CPU replay maximum difference',replay_error)
    print(json.dumps(comparisons,indent=2))
    print('Original path metrics',json.dumps(results['epoch1']['original'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'outputs/scene_editor/20261116_164847_773889');p.add_argument('--result',type=Path,default=ROOT/'outputs/custom_inference/20261116_165911_535854');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.source,a.result,a.output_dir)
