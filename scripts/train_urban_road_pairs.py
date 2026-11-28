"""Matched urban paired-supervision pilot with exact old/new replay.

--check-only reports missing/mismatched research assets without training.
Formal runs keep the original model, encoder and XY loss unchanged.
"""
from __future__ import annotations
import argparse,copy,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset,DataLoader
from shapely.geometry import LineString,Polygon
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.build_urban_road_pairs import sha,write
from scripts.train_handdrawn_pilot import CachedDataset,predict,summarize,inspect
from Dataset.replay import ReplayDataset,MixedReplayBatchSampler
from Model.pathgen_model_v1 import ModelConfig,PathGenModel
from Model.losses import PathLoss,PathLossConfig


def cross_lateral(path,origin,tangent):
    path=np.asarray(path);origin=np.asarray(origin);t=np.asarray(tangent);n=np.array([-t[1],t[0]])
    hits=[]
    for a,b in zip(path,path[1:]):
        x=float((a-origin)@t);y=float((b-origin)@t)
        if x*y>0 or abs(y-x)<1e-10:continue
        value=float((a-x/(y-x)*(b-a)-origin)@n)
        if not any(abs(value-v)<1e-6 for v in hits):hits.append(value)
    return hits[0] if len(hits)==1 else None


def paired_metrics(pred,rows,truth):
    pred=np.asarray(pred);result=summarize(pred,rows);outside=[];pairs={};guides={};coverage=0;exit_errors=[];band_out=[]
    for i,r in enumerate(rows):
        md=r['metadata'];label=truth[md['truth_key']]
        road=Polygon(label['road_polygon']);outside.append(LineString(pred[i]).difference(road.buffer(.002)).length)
        actual=cross_lateral(pred[i],label['section_origin'],label['section_tangent'])
        desired=cross_lateral(r['gt_path'],label['section_origin'],label['section_tangent'])
        if desired is None:raise ValueError('GT missing or ambiguous fixed evaluation section')
        pairs.setdefault(md['road_pair_group'],[]).append((desired,actual))
        guides.setdefault(md['guide_group'],[]).append(i)
        if actual is not None:
            coverage+=1;exit_errors.append(abs(actual-desired));band_out.append(abs(actual-desired)>label['parameters']['lane_width_m']/2)
    xx=[];yy=[];complete=0
    for values in pairs.values():
        if len(values)<2 or any(v[1] is None for v in values):continue
        x=np.array([v[0] for v in values]);y=np.array([v[1] for v in values]);xx.extend(x-x.mean());yy.extend(y-y.mean());complete+=1
    denominator=float(np.dot(xx,xx));gain=float(np.dot(xx,yy)/denominator) if denominator>1e-8 else None
    spread=[]
    for indices in guides.values():
        if len(indices)>1:spread.append(max(float(np.linalg.norm(pred[a,1:]-pred[b,1:],axis=1).mean()) for j,a in enumerate(indices) for b in indices[j+1:]))
    result.update(road_response_gain=gain,exit_section_coverage=coverage/len(rows),complete_road_groups=complete,
        road_groups=len(pairs),exit_lateral_mae_m=float(np.mean(exit_errors)) if exit_errors else None,
        target_exit_band_outside_fraction=float(np.mean(band_out)) if band_out else None,
        centerline_outside_case_fraction=float(np.mean(np.asarray(outside)>.05)),
        guide_output_spread_m=float(np.mean(spread)) if spread else None)
    result['by_kind']={kind:summarize(pred[ix], [rows[i] for i in ix]) for kind in sorted({r['metadata']['kind'] for r in rows})
        for ix in [[i for i,r in enumerate(rows) if r['metadata']['kind']==kind]]}
    result['by_quality']={q:summarize(pred[ix],[rows[i] for i in ix]) for q in sorted({r['metadata']['quality'] for r in rows})
        for ix in [[i for i,r in enumerate(rows) if r['metadata']['quality']==q]]}
    return result


def preflight(cfg):
    root=Path(cfg['data_dir']);paths={k:root/'audit'/f'{k}.jsonl' for k in ('train','val','test','train_guide_follows_road')}
    paths.update(init=Path(cfg['init_checkpoint']),old_train=Path(cfg['replay']['path']),old_val=Path(cfg['old_val_path']),
                 val_truth=root/'val_truth.json',test_truth=root/'test_truth.json',manifest=root/'manifest.json')
    issues=[f'Missing {k}: {p}' for k,p in paths.items() if not p.is_file()]
    fingerprints={}
    if paths['init'].is_file():
        actual=sha(paths['init']);fingerprints['init']=actual
        if actual!=cfg['expected_init_sha256']:
            issues.append(f'Initialization SHA mismatch: expected {cfg["expected_init_sha256"]}, actual {actual}; same filename is not sufficient')
    if paths['manifest'].is_file():
        manifest=json.loads(paths['manifest'].read_text())
        for name in ('train','val','test','train_guide_follows_road'):
            if paths[name].is_file():
                actual=sha(paths[name]);fingerprints[name]=actual
                if actual!=manifest['files'].get(f'audit/{name}.jsonl'):issues.append(f'Generated data changed since generation: {name}')
    if all(paths[k].is_file() for k in ('train','val','test')):
        families={};ids={}
        for name in ('train','val','test'):
            rows=[json.loads(line) for line in paths[name].read_text().splitlines() if line.strip()]
            families[name]={r['prototype_family'] for r in rows};ids[name]={r['id'] for r in rows}
            if len(ids[name])!=len(rows):issues.append(f'Duplicate sample IDs: {name}')
        for a,b in (('train','val'),('train','test'),('val','test')):
            if families[a]&families[b] or ids[a]&ids[b]:issues.append(f'New-data split overlap: {a}/{b}')
    if cfg['replay']['old_per_batch']+cfg['replay']['new_per_batch']!=cfg['batch_size']:issues.append('Replay ratio differs from batch size')
    return dict(ready=not issues,issues=issues,paths={k:str(v) for k,v in paths.items()},fingerprints=fingerprints)


def registered_success(metrics,baseline,old,old_baseline,limits):
    gain=metrics['road_response_gain'];spread=metrics['guide_output_spread_m']
    return bool(metrics['ade_valid_m']<=baseline['ade_valid_m']*(1-limits['ade_improvement_min_fraction'])
        and gain is not None and limits['response_gain_min']<=gain<=limits['response_gain_max']
        and metrics['exit_section_coverage']==1 and metrics['centerline_outside_case_fraction']<=limits['outside_case_fraction_max']
        and spread is not None and spread<=limits['guide_output_spread_max_m']
        and old['ade_valid_m']<=old_baseline['ade_valid_m']*(1+limits['old_ade_relative_increase_max']))


def plot_cases(rows,before,after,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(16,11),layout='constrained')
    for ax,kind in zip(axes.flat,sorted({r['metadata']['kind'] for r in rows})):
        i=next(i for i,r in enumerate(rows) if r['metadata']['kind']==kind and r['metadata']['quality']=='clean' and r['metadata']['guide_variant']==1 and r['metadata']['road_amplitude_m']>0)
        row=rows[i]
        for field in ('lane_markings','road_boundaries','stop_lines','crosswalks'):
            for obj in row[field]:
                p=np.asarray(obj['points']);ax.plot(-p[:,1],p[:,0],c='#aaaaaa',lw=.7)
        paths=[(row['reference_line'],'Guide','#e99a00','--'),(row['gt_path'],'GT','#159447','-'),(before[i],'Baseline','#8f63bf','-'),(after[i],'Selected','#db3030','-')]
        for p,label,color,style in paths:
            p=np.asarray(p);ax.plot(-p[:,1],p[:,0],label=label,c=color,ls=style,lw=1.5)
        extent=np.concatenate([np.asarray(p) for p,*_ in paths]);ax.set_xlim(-extent[:,1].max()-5,-extent[:,1].min()+5);ax.set_ylim(-5,extent[:,0].max()+5)
        ax.set_aspect('equal');ax.set_title(kind);ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(destination,dpi=130);plt.close(fig)


def run(cfg,condition,seed,device,resume=None):
    report=preflight(cfg)
    if not report['ready']:raise ValueError(json.dumps(report,ensure_ascii=False,indent=2))
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose --device cpu explicitly only if intended')
    torch.set_num_threads(cfg.get('cpu_threads',2));device=torch.device(device)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    paths=report['paths'];train_key='train' if condition=='paired' else 'train_guide_follows_road'
    train_rows,tm=inspect(paths[train_key]);val_rows,vm=inspect(paths['val'])
    if set(tm['families'])&set(vm['families']):raise ValueError('Train/val family leakage')
    from train import inspect_split
    old_tm=inspect_split(paths['old_train']);old_rows,old_vm=inspect(paths['old_val'])
    if set(old_tm['worlds'])&set(old_vm['worlds']):raise ValueError('Old train/validation overlap')
    if (set(tm['worlds'])|set(vm['worlds']))&(set(old_tm['worlds'])|set(old_vm['worlds'])):raise ValueError('New/old world overlap')
    new=CachedDataset(train_rows);val=CachedDataset(val_rows);old_val=CachedDataset(old_rows)
    truth=json.loads(Path(paths['val_truth']).read_text())
    init=torch.load(paths['init'],map_location='cpu',weights_only=False)
    for name,current in [('train',old_tm),('val',old_vm)]:
        expected=init.get('splits',{}).get(name,{}).get('sha256')
        if expected is not None and expected!=current['sha256']:
            raise ValueError(f'Old {name} differs from initialization checkpoint split; sync the matching data')
    model=PathGenModel(ModelConfig(**init['config']['model'])).to(device);model.load_state_dict(init['model'],strict=True)
    loss_cfg=init['config'].get('loss',{});criterion=PathLoss(PathLossConfig(**loss_cfg))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=4,min_lr=1e-6)
    sampler=MixedReplayBatchSampler(old_tm['samples'],len(new),cfg['replay']['old_per_batch'],cfg['replay']['new_per_batch'],cfg['replay']['steps_per_epoch'],seed+9000)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(ConcatDataset([ReplayDataset(paths['old_train']),new]),batch_sampler=sampler,generator=generator,num_workers=0)
    out=Path(cfg['output_dir'])/f'{condition}_seed{seed}'
    if out.exists() and any(out.iterdir()) and not resume:raise ValueError('Output exists; choose a new output_dir or --resume')
    out.mkdir(parents=True,exist_ok=True)
    provenance=dict(config=cfg,condition=condition,seed=seed,new_train=tm,new_val=vm,old_train=old_tm,old_val=old_vm,
        init_sha256=report['fingerprints']['init'],source_hashes={str(p):sha(p) for p in [Path('Model/pathgen_model_v1.py'),Path('Model/losses.py'),Path('Dataset/dataset.py')]})
    resume_state=None
    if resume:
        resume_state=torch.load(resume,map_location='cpu',weights_only=False)
        if resume_state['provenance']!=provenance:raise ValueError('Resume provenance mismatch')
    write(out/'provenance.json',provenance)
    writer=None
    if cfg.get('tensorboard',True):
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/'tensorboard'))
    val_baseline=paired_metrics(predict(model,val,device,cfg['batch_size']),val_rows,truth)
    old_baseline=summarize(predict(model,old_val,device,cfg['batch_size']),old_rows)
    best=val_baseline['ade_valid_m'];stale=0;start=1
    def payload(epoch):
        return dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            config=dict(model=init['config']['model'],loss=loss_cfg,max_lines=32,max_points=32),
            provenance=provenance,best_val_ade_m=best,stale_epochs=stale,torch_rng=torch.get_rng_state(),
            generator_rng=generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
    if resume:
        state=resume_state
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        best=state['best_val_ade_m'];stale=state['stale_epochs'];start=state['epoch']+1
        torch.set_rng_state(state['torch_rng']);generator.set_state(state['generator_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        torch.save(payload(0),out/'best.pt');write(out/'baseline_val.json',dict(new=val_baseline,old=old_baseline))
    for epoch in range(start,cfg['epochs']+1):
        tick=time.monotonic();sampler.set_epoch(epoch);model.train();losses=[]
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            loss=criterion(model.forward_batch(batch),batch['gt_path'],valid_mask=batch['gt_valid_mask'])['total']
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        current=paired_metrics(predict(model,val,device,cfg['batch_size']),val_rows,truth)
        old=summarize(predict(model,old_val,device,cfg['batch_size']),old_rows)
        guard=old['ade_valid_m']<=old_baseline['ade_valid_m']*(1+cfg['criteria']['old_ade_relative_increase_max'])
        metric=current['ade_valid_m'];scheduler.step(metric);improved=guard and metric<best
        if improved:best=metric;stale=0
        else:stale+=1
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val=current,old_val=old,guard_passed=guard,
                    lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-tick)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        torch.save(payload(epoch),out/'last.pt')
        if improved:torch.save(payload(epoch),out/'best.pt')
        gain=current['road_response_gain'];gain_text=f'{gain:.3f}' if gain is not None else 'missing'
        print(f'{condition} seed{seed} epoch {epoch}/{cfg["epochs"]} loss={record["loss"]:.5f} val_ADE={metric:.4f}m response={gain_text} old_ADE={old["ade_valid_m"]:.4f}m lr={record["lr"]:.2g} time={record["seconds"]:.1f}s'+(' [best]' if improved else '')+(' [old guard rejected]' if not guard else ''),flush=True)
        if writer:
            for key,value in dict(loss=record['loss'],val_ADE=metric,old_ADE=old['ade_valid_m'],response_gain=gain,lr=record['lr']).items():
                if value is not None:writer.add_scalar(key,value,epoch)
        if cfg['early_stop_patience']>0 and stale>=cfg['early_stop_patience']:break
    # Test is evaluated only after selection; it never controls epochs or best.
    test_rows,test_m=inspect(paths['test'])
    if set(test_m['families'])&(set(tm['families'])|set(vm['families'])):raise ValueError('Test family leakage')
    test=CachedDataset(test_rows);test_truth=json.loads(Path(paths['test_truth']).read_text())
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model'])
    after=predict(model,test,device,cfg['batch_size']);empty=predict(model,test,device,cfg['batch_size'],True)
    after_old=summarize(predict(model,old_val,device,cfg['batch_size']),old_rows)
    result=paired_metrics(after,test_rows,test_truth);empty_result=paired_metrics(empty,test_rows,test_truth)
    model.load_state_dict(init['model']);before=predict(model,test,device,cfg['batch_size']);baseline=paired_metrics(before,test_rows,test_truth)
    write(out/'summary.json',dict(condition=condition,seed=seed,best_epoch=selected['epoch'],baseline=baseline,
        selected=result,empty_bev=empty_result,old_baseline=old_baseline,old_selected=after_old,
        criteria=cfg['criteria'],passes_registered_criteria=registered_success(result,baseline,after_old,old_baseline,cfg['criteria']),
        limitations=['Synthetic formulas shared across independent parameter families; not arbitrary urban generalization.',
                     'Centreline and target exit section only; no vehicle envelope or closed-loop guarantee.']))
    np.savez_compressed(out/'test_predictions.npz',before=before,selected=after,empty_bev=empty,ids=np.array([r['id'] for r in test_rows]))
    plot_cases(test_rows,before,after,out/'test_comparison.png')
    if writer:writer.close()
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/train_urban_road_pairs_v1.json')
    p.add_argument('--condition',choices=('paired','guide_follows_road'),default='paired');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=('cpu','cuda'));p.add_argument('--check-only',action='store_true');p.add_argument('--resume',type=Path)
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    if a.check_only:
        result=preflight(cfg);print(json.dumps(result,ensure_ascii=False,indent=2));sys.exit(0 if result['ready'] else 2)
    run(cfg,a.condition,a.seed,a.device or cfg['device'],a.resume)
