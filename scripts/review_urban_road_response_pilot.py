"""Compare saved A/B predictions on identical paired-road development inputs.

No checkpoints are executed. Read baseline/best/last/fixed-epoch predictions
already written by train_handdrawn_pilot.py. Observed-curb intersections are
centerline diagnostics, not a physical road or vehicle collision evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_prototype_families import write


def section_value(path, section):
    p = np.asarray(path,float); center = np.asarray(section['center']); tangent = np.asarray(section['tangent'])
    normal = np.array([-tangent[1],tangent[0]])
    longitudinal = (p-center) @ tangent
    hits = []
    for i in range(len(p)-1):
        a,b = longitudinal[i:i+2]
        if a*b > 0 or abs(b-a) < 1e-10:
            continue
        point = p[i] + (-a/(b-a))*(p[i+1]-p[i])
        value = float((point-center) @ normal)
        if not hits or abs(value-hits[-1]) > 1e-6:
            hits.append(value)
    return hits[0] if len(hits) == 1 else None


def paired_metrics(predictions, rows):
    pred = np.asarray(predictions); gt = np.asarray([r['gt_path'] for r in rows])
    if pred.shape != gt.shape or not np.isfinite(pred).all():
        raise ValueError('Prediction shape/order or finiteness failure')
    error = np.linalg.norm(pred[:,1:]-gt[:,1:],axis=-1)
    by_pair = {}; by_road = {}; matches = []; curb = []
    for i,r in enumerate(rows):
        section = r['road_response_section']
        v = section_value(pred[i],section); target = section_value(gt[i],section)
        if target is None:
            raise ValueError('GT lacks a unique evaluation cross section')
        group = by_pair.setdefault((r['prototype_id'],r['guide_variant']),{})
        a = r['road_shift_m']
        # Fixed-road control training rows intentionally repeat; held-out rows do not.
        group[a] = (v,target)
        if v is not None:
            matches.append(abs(v-target))
            by_road.setdefault((r['prototype_id'],a),[]).append(v)
        line = LineString(pred[i])
        curb.append(any(line.intersects(LineString(o['points'])) for o in r['road_boundaries']))
    gains=[]; deltas=[]; signs=[]
    for group in by_pair.values():
        if -1. not in group or 1. not in group:
            continue
        lo,hi=group[-1.],group[1.]
        if lo[0] is None or hi[0] is None or abs(hi[1]-lo[1]) < .5:
            continue
        observed=hi[0]-lo[0]; expected=hi[1]-lo[1]
        gains.append(observed/expected); deltas.append(abs(observed-expected)); signs.append(observed*expected>0)
    jitter=[np.ptp(v) for v in by_road.values() if len(v)>1]
    return dict(samples=len(rows), ade_m=float(error.mean()), fde_m=float(np.linalg.norm(pred[:,-1]-gt[:,-1],axis=-1).mean()),
        ade_by_road_shift_m={str(a):float(error[[i for i,r in enumerate(rows) if r['road_shift_m']==a]].mean()) for a in sorted({r['road_shift_m'] for r in rows})},
        exit_cross_section_coverage=len(matches)/len(rows),
        exit_lateral_mae_m=float(np.mean(matches)) if matches else None,
        paired_exit_gain_mean=float(np.mean(gains)) if gains else None,
        paired_exit_gain_min=float(np.min(gains)) if gains else None,
        paired_exit_gain_max=float(np.max(gains)) if gains else None,
        paired_exit_delta_error_m=float(np.mean(deltas)) if deltas else None,
        paired_direction_accuracy=float(np.mean(signs)) if signs else None,
        valid_response_pairs=len(gains), expected_response_pairs=len(by_pair),
        mean_exit_range_across_guides_m=float(np.mean(jitter)) if jitter else None,
        observed_curb_centerline_intersection_fraction=float(np.mean(curb)))


def load_arm(folder):
    cfg=json.loads((folder/'config.json').read_text())
    manifest=json.loads((folder/'data_manifest.json').read_text())
    data={}
    for split in ('train','val'):
        source=Path(cfg[split+'_path']);raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=manifest[split]['sha256']:
            raise ValueError('Data changed after training: '+split)
        data[split]=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    rows=data['val'];train_rows=data['train']
    results={}; arrays={}
    for phase in ('baseline','best','last','epoch_001','epoch_009'):
        path=folder/f'{phase}_predictions.npz'
        if not path.exists():continue
        saved=np.load(path); arrays[phase]=saved['val']
        result=paired_metrics(saved['val'],rows)
        training=paired_metrics(saved['train'],train_rows)
        training['by_prototype']={}
        for proto in sorted({r['prototype_id'] for r in train_rows}):
            ids=[i for i,r in enumerate(train_rows) if r['prototype_id']==proto]
            training['by_prototype'][proto]=paired_metrics(saved['train'][ids],[train_rows[i] for i in ids])
        result['training']=training
        if 'val_empty_bev' in saved:
            result['empty_bev']=paired_metrics(saved['val_empty_bev'],rows)
        prior=json.loads((folder/f'{phase}_metrics.json').read_text())
        if 'old_val' in prior:
            result['old_validation']=prior['old_val']
        results[phase]=result
    if not {'baseline','best','last'}<=set(results):
        raise ValueError('Training baseline/best/last outputs are incomplete')
    return cfg,rows,results,arrays


def plot(rows, arms, phase, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    selected=[next(i for i,r in enumerate(rows) if r['guide_variant']==1 and r['road_shift_m']==a) for a in (-1.,0.,1.)]
    points=np.concatenate([np.asarray(o['points']) for i in selected for field in ('lane_markings','road_boundaries','stop_lines','crosswalks') for o in rows[i][field]])
    fig,axes=plt.subplots(2,3,figsize=(17,14),layout='constrained')
    for row,(arm,arrays) in enumerate(arms.items()):
        for col,i in enumerate(selected):
            ax=axes[row,col];r=rows[i]
            for field in ('lane_markings','road_boundaries','stop_lines','crosswalks'):
                for obj in r[field]:
                    p=np.asarray(obj['points'])
                    if field in ('stop_lines','crosswalks'):p=np.r_[p,p[:1]]
                    ax.plot(-p[:,1],p[:,0],color='#9aa6b2',lw=.8)
            for p,c,label in [(r['gt_path'],'#15965b','GT'),(r['reference_line'],'#df9b17','相同 Guide'),
                               (arrays['baseline'][i],'#8d6eb1','原模型'),(arrays[phase][i],'#dc5152',f'{arm} / {phase}')]:
                p=np.asarray(p);ax.plot(-p[:,1],p[:,0],color=c,lw=1.6,label=label)
            ax.set(xlim=(-points[:,1].max()-3,-points[:,1].min()+3),ylim=(-3,points[:,0].max()+3),
                   title=f'{arm} / 道路{r["road_shift_m"]:+.1f}m',xlabel='右向 -y / m',ylabel='前向 x / m')
            ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('同一开发验证原型：固定 Guide，改变道路；不代表独立泛化证明',fontsize=15)
    fig.savefig(destination,dpi=125);plt.close(fig)


def plot_response(folder, destination):
    """Center each Guide's road response at its zero-shift case before averaging."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    cfg=json.loads((folder/'config.json').read_text())
    rows={split:[json.loads(line) for line in Path(cfg[split+'_path']).read_text().splitlines() if line.strip()]
          for split in ('train','val')}
    groups=[(split,proto) for split in rows for proto in sorted({r['prototype_id'] for r in rows[split]})]
    fig,axes=plt.subplots(1,len(groups),figsize=(6*len(groups),5.5),layout='constrained')
    for ax,(split,proto) in zip(np.atleast_1d(axes),groups):
        for phase in ('baseline','epoch_001','last'):
            pred=np.load(folder/f'{phase}_predictions.npz')[split]
            triplets={}
            for i,r in enumerate(rows[split]):
                if r['prototype_id']==proto:
                    section=r['road_response_section']
                    triplets.setdefault(r['guide_variant'],{})[r['road_shift_m']]=(
                        section_value(pred[i],section),section_value(r['gt_path'],section))
            x=[];y=[]
            for group in triplets.values():
                if set(group)!={-1.,0.,1.} or any(v[0] is None for v in group.values()):continue
                x.append([group[a][1]-group[0.][1] for a in (-1.,0.,1.)])
                y.append([group[a][0]-group[0.][0] for a in (-1.,0.,1.)])
            if x:ax.plot(np.mean(x,0),np.mean(y,0),marker='o',label=phase)
        ax.plot([-1,1],[-1,1],'k--',label='理想响应')
        ax.set(title=f'B组 / {split} / 原型{proto}',xlabel='GT出口位移（相对原道路）/ m',
               ylabel='预测出口位移（相对原道路）/ m',xlim=(-1.15,1.15),ylim=(-1.15,1.15))
        ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('已见训练原型与右转开发验证：固定Guide的配对出口响应；不等于泛化证明')
    fig.savefig(destination,dpi=140);plt.close(fig)


def review(a,b,output):
    ca,ra,ma,pa=load_arm(a);cb,rb,mb,pb=load_arm(b)
    if ra!=rb:raise ValueError('A/B evaluated different ordered validation inputs')
    # Treat this as a matched experiment only when the protocol actually matches.
    allowed={'train_path','output_dir'}
    if {k:v for k,v in ca.items() if k not in allowed}!={k:v for k,v in cb.items() if k not in allowed}:
        raise ValueError('A/B configurations differ beyond training input and output path')
    np.testing.assert_allclose(pa['baseline'],pb['baseline'],rtol=1e-5,atol=1e-4)
    output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mpl_cache'))
    result=dict(A=ma,B=mb,validation_samples=len(ra),protocol_checked=True,
                scope='Paired held-out source07 development evaluation; repeatedly used prototype, not fresh independent road generalization.',
                limitations=['Observed-curb centerline intersection only; no complete physical polygon or vehicle collision guarantee.',
                             'Always inspect exit coverage and response-pair counts along with gain.',
                             'A repeats fixed-road samples to match Guide exposure; unique new inputs differ.',
                             'If best remains epoch0, inspect fixed-epoch and last results plus old-validation guard.'])
    write(output/'summary.json',result)
    for phase in ('best','last','epoch_001'):
        if phase in pa and phase in pb:plot(ra,{'A':pa,'B':pb},phase,output/f'{phase}.png')
    plot_response(b,output/'training_response.png')
    for name,metrics in [('A',ma),('B',mb)]:
        for phase,values in metrics.items():
            print(name,phase,dict(ADE=values['ade_m'],gain=values['paired_exit_gain_mean'],
                  coverage=values['exit_cross_section_coverage'],pairs=values['valid_response_pairs'],
                  old_ADE=values.get('old_validation',{}).get('ade_valid_m')))
            for proto,v in values['training']['by_prototype'].items():
                print(name,phase,'train prototype',proto,dict(ADE=v['ade_m'],gain=v['paired_exit_gain_mean']))
    print('Review:',output)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a',type=Path,default=ROOT/'outputs/training_urban_road_response_v1_A')
    p.add_argument('--b',type=Path,default=ROOT/'outputs/training_urban_road_response_v1_B')
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();review(args.a,args.b,args.output_dir)
