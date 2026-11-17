"""Controlled test of the existing model's ability to read road geometry.

Guide/nav are identical for every row. Only two physical boundary curves vary;
GT follows the independent road center. No manual prototype coordinates used.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from shapely.geometry import LineString,Polygon

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Dataset.dataset import encode_sample
from Model.pathgen_model_v1 import ModelConfig,PathGenModel
from Model.losses import PathLoss,PathLossConfig

MODEL_KEYS=('bev_points','point_mask','polyline_mask','polyline_attr','guide','navigation')


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def arc(p):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]


def sample_path(p,stations=np.arange(81.)):
    length=arc(p)
    if length[-1]<max(stations)-1e-8:raise ValueError('Path coverage insufficient; no extrapolation')
    return np.c_[np.interp(stations,length,p[:,0]),np.interp(stations,length,p[:,1])]


def make_row(family,amplitude,parameters):
    x=np.linspace(-15,130,1451)
    u=np.clip((x-parameters['start'])/parameters['length'],0,1)
    q=u**3*(10-15*u+6*u*u)
    y=amplitude*(q+parameters['bend']*64*u**3*(1-u)**3)
    center=np.c_[x,y]
    slope=np.gradient(y,x);normal=np.c_[-slope,np.ones(len(slope))]
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    left=center+parameters['width']/2*normal;right=center-parameters['width']/2*normal
    gt=sample_path(center[x>=0])
    row=dict(id=f'{family}_a{amplitude:+.6f}',world_id=f'{family}_a{amplitude:+.6f}',family_id=family,
        navigation='straight',reference_line=np.c_[np.arange(81.),np.zeros(81)].tolist(),gt_path=gt.tolist(),
        lane_markings=[],road_boundaries=[dict(id='boundary_A',points=left.tolist(),confidence=1.),
                                        dict(id='boundary_B',points=right.tolist(),confidence=1.)],stop_lines=[],crosswalks=[])
    road=Polygon(np.r_[left,right[::-1]])
    if not road.is_valid or not road.covers(LineString(gt)):raise ValueError('Invalid physical geometry/GT')
    label=dict(amplitude_m=amplitude,parameters=parameters,road_polygon=list(road.exterior.coords),
               status='synthetic_physical_truth_for_controlled_test_only')
    return row,label


def build_data(cfg):
    result={};labels={}
    for split,salt,count in [('train',0,cfg['train_families']),('val',1,cfg['val_families']),('test',2,cfg['test_families'])]:
        rng=np.random.default_rng(np.random.SeedSequence([cfg['data_seed'],salt]));rows=[];truth=[]
        for i in range(count):
            p=dict(width=float(rng.uniform(*cfg['width_m'])),start=float(rng.uniform(*cfg['transition_start_m'])),
                length=float(rng.uniform(*cfg['transition_length_m'])),bend=float(rng.uniform(*cfg['bend_fraction'])))
            if split=='test':amplitudes=cfg['test_amplitudes_m']
            else:
                a=float(rng.uniform(*cfg['train_amplitude_abs_m']));amplitudes=[-a,a]
            for a in amplitudes:
                row,label=make_row(f'{split}_{i:03d}',float(a),p);rows.append(row);truth.append(label)
        result[split]=rows;labels[split]=truth
    family_sets=[{r['family_id'] for r in result[k]} for k in result]
    if any(a&b for i,a in enumerate(family_sets) for b in family_sets[i+1:]):raise ValueError('Family leakage')
    reference=result['train'][0]['reference_line']
    if not all(r['reference_line']==reference and r['navigation']=='straight' for rows in result.values() for r in rows):
        raise ValueError('Guide/nav intervention failed')
    return result,labels


class EncodedDataset(Dataset):
    def __init__(self,rows):
        self.rows=rows;self.items=[encode_sample(r) for r in rows]
        for item in self.items:
            if int(item['polyline_mask'].sum())!=2:raise ValueError('Unexpected retained boundary count')
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]


def geometry_baseline(encoded):
    curves=[encoded['bev_points'][i,encoded['point_mask'][i],:2].numpy().astype(float) for i in range(2)]
    curves=[p if p[-1,0]>p[0,0] else p[::-1] for p in curves]
    if any(np.any(np.diff(p[:,0])<=0) for p in curves):raise ValueError('Baseline needs x-monotone boundaries')
    x=np.linspace(0,100,2001)
    ys=[np.interp(x,p[:,0],p[:,1]) for p in curves]
    return sample_path(np.c_[x,(ys[0]+ys[1])/2])


def compact_padding(batch):
    """Drop only columns masked in every sample; learned parameters unchanged."""
    active=torch.nonzero(batch['polyline_mask'].any(0),as_tuple=False).flatten()
    keep=int(active[-1])+1 if len(active) else 1
    result=dict(batch)
    for key in ('bev_points','point_mask','polyline_mask','polyline_attr'):
        result[key]=batch[key][:,:keep]
    return result


def predict(model,dataset,device,batch_size,empty=False):
    model.eval();parts=[]
    with torch.inference_mode():
        for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
            batch=compact_padding(batch)
            inputs={k:batch[k].to(device) for k in MODEL_KEYS}
            if empty:
                for k in ('bev_points','point_mask','polyline_mask','polyline_attr'):inputs[k]=torch.zeros_like(inputs[k])
            parts.append(model.forward_batch(inputs).cpu().numpy())
    return np.concatenate(parts)


def exit_y(p,x=70.):
    hit=[]
    for a,b in zip(p,p[1:]):
        if (a[0]-x)*(b[0]-x)>0 or abs(b[0]-a[0])<1e-9:continue
        y=float(a[1]+(x-a[0])/(b[0]-a[0])*(b[1]-a[1]))
        if not hit or abs(y-hit[-1])>1e-7:hit.append(y)
    return hit[0] if len(hit)==1 else None


def describe(pred,rows,truth,indices=None):
    indices=list(range(len(rows))) if indices is None else list(indices)
    gt=np.asarray([rows[i]['gt_path'] for i in indices]);p=pred[indices]
    errors=np.linalg.norm(p[:,1:]-gt[:,1:],axis=-1);outside=[];x=[];response=[];family={}
    for j,i in enumerate(indices):
        road=Polygon(truth[i]['road_polygon']);line=LineString(pred[i]);outside.append(float(line.difference(road).length))
        e=exit_y(pred[i]);a=truth[i]['amplitude_m']
        if e is not None:
            x.append(a);response.append(e);family.setdefault(rows[i]['family_id'],[]).append((a,e))
    gain=float(np.polyfit(x,response,1)[0]) if len(set(x))>1 else None
    sign=[np.sign(a)==np.sign(b) for a,b in zip(x,response) if abs(a)>.01]
    monotonic=[]
    for pairs in family.values():
        pairs.sort()
        if len(pairs)>1:monotonic.extend(float(y[1]-z[1])>=-.02 for z,y in zip(pairs,pairs[1:]))
    return dict(samples=len(indices),ade_m=float(errors.mean()),fde_m=float(np.linalg.norm(p[:,-1]-gt[:,-1],axis=1).mean()),
        lateral_mae_indexed_m=float(np.abs(p[:,1:,1]-gt[:,1:,1]).mean()),
        response_gain=gain,exit_cross_section_coverage=len(response)/len(indices),
        exit_lateral_mae_m=float(np.mean(np.abs(np.array(response)-np.array(x)))) if response else None,
        response_sign_accuracy=float(np.mean(sign)) if sign else None,
        monotonic_pair_fraction=float(np.mean(monotonic)) if monotonic else None,
        centerline_outside_case_fraction=float(np.mean(np.array(outside)>.05)),mean_outside_length_m=float(np.mean(outside)))


def full_metrics(pred,empty,rows,truth):
    inside=[i for i,t in enumerate(truth) if abs(t['amplitude_m'])<=3.5]
    extra=[i for i,t in enumerate(truth) if abs(t['amplitude_m'])>3.5]
    return dict(id=describe(pred,rows,truth,inside),extrapolation=describe(pred,rows,truth,extra),
                empty_id=describe(empty,rows,truth,inside))


def success(metrics,cfg):
    m=metrics['id'];empty=metrics['empty_id'];t=cfg['success_thresholds']
    gain=m['response_gain']
    return bool(gain is not None and m['ade_m']<t['id_ade_max_m'] and t['response_gain_min']<=gain<=t['response_gain_max']
        and m['exit_cross_section_coverage']==1 and m['centerline_outside_case_fraction']<=t['id_centerline_outside_case_fraction_max']
        and empty['ade_m']>=t['empty_to_normal_ade_ratio_min']*m['ade_m'])


def train_one(cfg,mode,seed,sets,truth,device,folder,checkpoint):
    folder.mkdir();torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    model=PathGenModel(ModelConfig(**cfg['model'])).to(device)
    if mode=='pretrained':model.load_state_dict(checkpoint['model'],strict=True)
    criterion=PathLoss(PathLossConfig(**cfg['loss']))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=10,min_lr=1e-6)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(sets['train'],batch_size=cfg['batch_size'],shuffle=True,generator=generator,num_workers=0)
    best=float('inf');stale=0;target_count=0;started=time.monotonic()
    for epoch in range(1,cfg['epochs']+1):
        model.train();losses=[]
        for batch in loader:
            batch=compact_padding(batch)
            batch={k:v.to(device) for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            pred=model.forward_batch(batch);loss=criterion(pred,batch['gt_path'])['total'];loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        val=predict(model,sets['val'],device,cfg['batch_size'])
        val_gt=np.array([r['gt_path'] for r in sets['val'].rows]);ade=float(np.linalg.norm(val[:,1:]-val_gt[:,1:],axis=-1).mean())
        scheduler.step(ade)
        if ade<best:
            improvement=best-ade;best=ade
            if improvement>=cfg['minimum_improvement_m']:stale=0
            else:stale+=1
            torch.save(dict(model=model.state_dict(),epoch=epoch,best_val_ade_m=best,
                config=dict(model=asdict(model.cfg) if hasattr(model,'cfg') else asdict(ModelConfig(**cfg['model'])),loss=cfg['loss'],max_lines=32,max_points=32)),folder/'best.pt')
        else:stale+=1
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val_ade_m=ade,best_val_ade_m=best,lr=optimizer.param_groups[0]['lr'],elapsed_s=time.monotonic()-started)
        with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if epoch==1 or epoch%10==0:print(f'{mode} seed{seed} epoch{epoch}: val={ade:.4f}m best={best:.4f}m elapsed={record["elapsed_s"]:.1f}s',flush=True)
        target_count=target_count+1 if ade<cfg['target_val_ade_m'] else 0
        if epoch>=cfg['min_epochs'] and (stale>=cfg['patience'] or target_count>=cfg['target_consecutive_epochs']):break
    best_saved=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(best_saved['model'])
    train_pred=predict(model,sets['train'],device,cfg['batch_size'])
    test_pred=predict(model,sets['test'],device,cfg['batch_size']);empty=predict(model,sets['test'],device,cfg['batch_size'],True)
    metrics=full_metrics(test_pred,empty,sets['test'].rows,truth['test']);metrics.update(best_epoch=best_saved['epoch'],trained_epochs=epoch,
        train=describe(train_pred,sets['train'].rows,truth['train']),elapsed_s=time.monotonic()-started)
    metrics['passes_registered_criteria']=success(metrics,cfg)
    np.savez_compressed(folder/'predictions.npz',train=train_pred,test=test_pred,empty_test=empty)
    write(folder/'metrics.json',metrics)
    print(f'FINISHED {mode} seed{seed}: {json.dumps(metrics["id"])}; passes={metrics["passes_registered_criteria"]}',flush=True)
    return metrics


def plot(output,data,truth,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for name,r in results.items():
        arr=np.load(output/name/'predictions.npz')['test'];a=np.array([t['amplitude_m'] for t in truth['test']]);y=np.array([exit_y(p) for p in arr],float)
        means=[np.nanmean(y[a==v]) for v in sorted(set(a))]
        axes[0].plot(sorted(set(a)),means,marker='o',label=name)
        h=[json.loads(l) for l in (output/name/'history.jsonl').read_text().splitlines()]
        axes[1].plot([v['epoch'] for v in h],[v['val_ade_m'] for v in h],label=name)
    baseline_path=output/'baseline_predictions.npz'
    if baseline_path.exists():
        baseline=np.load(baseline_path)['test'];a=np.array([t['amplitude_m'] for t in truth['test']])
        y=np.array([exit_y(p) for p in baseline],float)
        axes[0].plot(sorted(set(a)),[np.nanmean(y[a==v]) for v in sorted(set(a))],
                     color='gray',linestyle=':',label='original mixed weights')
    axes[0].plot([-4,4],[-4,4],'k--',label='ideal geometry response');axes[0].set(xlabel='Road exit center y / m',ylabel='Predicted y at world x=70m',title='Fixed Guide and navigation; held-out road families')
    axes[1].set(xlabel='Epoch',ylabel='Validation ADE / m',yscale='log',title='Unchanged architecture and XY loss')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'response.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,6),layout='constrained')
    name=next(iter(results));saved=np.load(output/name/'predictions.npz');pred=saved['test']
    empty=saved['empty_test'];baseline=np.load(baseline_path)['test'] if baseline_path.exists() else None
    for ax,amplitude in zip(axes,[-3,0,3]):
        i=next(i for i,t in enumerate(truth['test']) if t['amplitude_m']==amplitude)
        r=data['test'][i]
        for obj in r['road_boundaries']:
            p=np.array(obj['points']);ax.plot(p[:,0],p[:,1],color='gray',lw=1)
        for p,c,label in [(r['reference_line'],'#d79a20','fixed Guide'),(r['gt_path'],'#188c56','road-derived GT'),(pred[i],'#d54b54',name)]:
            p=np.asarray(p);ax.plot(p[:,0],p[:,1],c=c,label=label)
        ax.plot(empty[i,:,0],empty[i,:,1],color='#779bc8',ls='--',label='trained model, empty BEV')
        if baseline is not None:ax.plot(baseline[i,:,0],baseline[i,:,1],color='#888888',ls=':',label='original mixed weights')
        ax.set(xlim=(-5,85),ylim=(-7,7),title=f'Exit shift {amplitude:+}m',xlabel='x / m',ylabel='y / m');ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3);fig.savefig(output/'examples.png',dpi=150);plt.close(fig)


def run(cfg,output):
    output.mkdir(parents=True,exist_ok=False);os.environ.setdefault('MPLCONFIGDIR',str(output/'.mpl_cache'))
    torch.set_num_threads(cfg['cpu_threads'])
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])
    data,truth=build_data(cfg);sets={k:EncodedDataset(v) for k,v in data.items()};(output/'data').mkdir()
    manifests={}
    for split,rows in data.items():
        path=output/'data'/f'{split}.jsonl';path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        write(output/'data'/f'{split}_truth.json',truth[split]);manifests[split]=dict(sha256=sha(path),samples=len(rows),families=sorted({r['family_id'] for r in rows}))
    write(output/'config.json',cfg)
    checkpoint=torch.load(cfg['init_checkpoint'],map_location='cpu',weights_only=False)
    if ModelConfig(**checkpoint['config']['model'])!=ModelConfig(**cfg['model']):raise ValueError('Architecture differs from checkpoint')
    guide=np.array([r['reference_line'] for r in data['test']]);geometric=np.array([geometry_baseline(e) for e in sets['test'].items])
    baselines={'guide':describe(guide,data['test'],truth['test']),
               'encoded_boundary_midpoint':describe(geometric,data['test'],truth['test'])}
    pretrained=PathGenModel(ModelConfig(**cfg['model'])).to(device);pretrained.load_state_dict(checkpoint['model']);pretrained.eval()
    p=predict(pretrained,sets['test'],device,cfg['batch_size']);e=predict(pretrained,sets['test'],device,cfg['batch_size'],True)
    baselines['pretrained_before_training']=full_metrics(p,e,data['test'],truth['test']);del pretrained
    np.savez_compressed(output/'baseline_predictions.npz',test=p,empty_test=e)
    inside=[i for i,t in enumerate(truth['test']) if abs(t['amplitude_m'])<=3.5]
    write(output/'main_baselines.json',dict(guide=describe(guide,data['test'],truth['test'],inside),
        encoded_boundary_midpoint=describe(geometric,data['test'],truth['test'],inside)))
    write(output/'baselines.json',baselines);print('BASELINES',json.dumps(baselines),flush=True)
    results={}
    for seed in cfg['training_seeds']:
        for mode in cfg['initializations']:
            name=f'{mode}_seed{seed}';results[name]=train_one(cfg,mode,seed,sets,truth,device,output/name,checkpoint)
            write(output/'partial_results.json',results)
    summary=dict(device=str(device),torch_version=torch.__version__,data_manifests=manifests,
        padding_optimization='Only globally masked trailing polyline tokens are trimmed; effective L=2, original encoder capacity32; eval/gradient equivalence tested.',
        fixed_guide_sha256=hashlib.sha256(json.dumps(data['train'][0]['reference_line']).encode()).hexdigest(),
        fixed_navigation='straight',checkpoint_sha256=sha(cfg['init_checkpoint']),
        source_hashes={p:sha(ROOT/p) for p in ['Model/pathgen_model_v1.py','Model/losses.py','Dataset/dataset.py']},
        baselines=baselines,runs=results,all_runs_pass=all(r['passes_registered_criteria'] for r in results.values()),
        limitations=['Two clean boundaries, one lane and known target identity only; no intersections, occlusion, noise or lane association.',
          'Validation/test road families disjoint but share a smooth generator; interpolation is not unrestricted geometry generalization.',
          'Centerline containment only, no vehicle footprint or closed-loop dynamics guarantee.',
          'Passing demonstrates capacity on this controlled task, not sufficiency for all custom urban scenarios.'])
    write(output/'summary.json',summary);plot(output,data,truth,results)
    print('COMPLETE',output,'all registered criteria:',summary['all_runs_pass'],flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/road_conditioning_experiment_v1.json');p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run(json.loads(a.config.read_text()),a.output_dir)
