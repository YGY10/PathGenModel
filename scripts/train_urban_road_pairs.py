"""Matched urban paired-supervision pilot with exact old/new replay.

--check-only reports missing/mismatched research assets without training.
Formal runs keep the original model, encoder and XY loss unchanged.
"""
from __future__ import annotations
import argparse,copy,json,random,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset,DataLoader
from shapely.geometry import LineString,Polygon
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.build_urban_road_pairs import sha,write
from scripts import urban_pairs_v2 as v2
from scripts.train_handdrawn_pilot import CachedDataset,predict,summarize,inspect
from scripts.urban_response import PairedReplayBatchSampler,road_pairs,response_loss
from Dataset.replay import ReplayDataset,MixedReplayBatchSampler
from Model.pathgen_model_v1 import ModelConfig,PathGenModel
from Model.pathgen_model_v3 import PathGenModel as PathGenModelV3
from Model.pathgen_model_v4 import PathGenModel as PathGenModelV4
from Model.losses import PathLoss,PathLossConfig


def cross_lateral(path,origin,tangent):
    path=np.asarray(path);origin=np.asarray(origin);t=np.asarray(tangent);n=np.array([-t[1],t[0]])
    hits=[]
    distances=(path-origin)@t
    for i in np.flatnonzero((distances[:-1]*distances[1:]<=0)&(abs(np.diff(distances))>=1e-10)):
        a,b=path[i:i+2]
        x,y=map(float,distances[i:i+2])
        value=float((a-x/(y-x)*(b-a)-origin)@n)
        if not any(abs(value-v)<1e-6 for v in hits):hits.append(value)
    return hits[0] if len(hits)==1 else None


def observed_geometry(path, row):
    """Exact continuous reference-line geometry against observed finite segments.
    Not a vehicle-envelope or ground-truth physical collision certificate.
    """
    line = LineString(path)
    distances = {}
    for kind, elements in (
        ('curb', row['road_boundaries']),
        ('solid', [obj for obj in row['lane_markings'] if obj.get('line_style') == 'solid']),
    ):
        distances[kind] = min((line.distance(LineString(obj['points']))
                               for obj in elements if len(obj['points']) >= 2), default=float('inf'))
    short = max(0., 1.5-distances['curb'], 1.-distances['solid'])
    d = np.diff(path, axis=0)
    ds = np.linalg.norm(d, axis=1)
    angles = np.unwrap(np.arctan2(d[:,1], d[:,0]))
    curvature = np.abs(np.diff(angles)) / np.maximum(.05, (ds[:-1]+ds[1:])/2)
    return short, min(distances.values()) <= 1e-6, float(np.quantile(curvature,.99))


def selection_key(metrics):
    # Higher is better. ADE only breaks ties after road correctness and response.
    gain = metrics['road_response_gain']
    spread = metrics['guide_output_spread_m']
    return (metrics['joint_target_clear_fraction'],
            -metrics['observed_crossing_fraction'],
            -abs(1.-gain) if gain is not None else -float('inf'),
            -spread if spread is not None else -float('inf'),
            -metrics['ade_valid_m'])


def monitor_rows(path, per_scene, seed):
    # Bounded stratified reservoir: no need to cache the cumbersome old split.
    if not per_scene:
        return inspect(path)[0]
    rng = random.Random(seed)
    groups = {}; counts = {}
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            scene = row['metadata']['scene_type']
            group=groups.setdefault(scene,[]); counts[scene]=counts.get(scene,0)+1
            if len(group) < per_scene:
                group.append(row)
            else:
                index=rng.randrange(counts[scene])
                if index < per_scene:group[index]=row
    return [r for scene in sorted(groups) for r in groups[scene]]


def paired_metrics(pred,rows,truth,geometry=False):
    pred=np.asarray(pred);result=summarize(pred,rows);outside=[];pairs={};guides={};coverage=0;exit_errors=[];band_out=[]
    roads={};targets={};pair_metadata={};geometry_rows=[]
    for i,r in enumerate(rows):
        md=r['metadata'];key=md['truth_key'];label=truth[key]
        if key not in roads:
            roads[key]=Polygon(label['road_polygon']).buffer(.002)
            targets[key]=cross_lateral(r['gt_path'],label['section_origin'],label['section_tangent'])
        outside.append(LineString(pred[i]).difference(roads[key]).length)
        actual=cross_lateral(pred[i],label['section_origin'],label['section_tangent'])
        desired=targets[key]
        if geometry:
            short,crossed,kappa=observed_geometry(pred[i],r)
            in_target=(actual is not None and desired is not None and
                       abs(actual-desired)<=label['parameters']['lane_width_m']/2)
            geometry_rows.append((short<=.002, crossed, short, kappa,
                                 in_target and short<=.002 and outside[-1]<=.05))
        if desired is None:raise ValueError('GT missing or ambiguous fixed evaluation section')
        pairs.setdefault(md['road_pair_group'],[]).append((desired,actual))
        pair_metadata[md['road_pair_group']]=md
        guides.setdefault(md['guide_group'],[]).append(i)
        if actual is not None:
            coverage+=1;exit_errors.append(abs(actual-desired));band_out.append(abs(actual-desired)>label['parameters']['lane_width_m']/2)
    xx=[];yy=[];complete=0;moments={}
    for pair_id,values in pairs.items():
        if len(values)<2 or any(v[1] is None for v in values):continue
        x,y=np.asarray(values).T
        x=x-x.mean();y=y-y.mean()
        xx.extend(x);yy.extend(y);complete+=1
        moments[pair_id]=(float(x@y),float(x@x))
    denominator=float(np.dot(xx,xx));gain=float(np.dot(xx,yy)/denominator) if denominator>1e-8 else None
    spread=[]
    for indices in guides.values():
        if len(indices)>1:spread.append(max(float(np.linalg.norm(pred[a,1:]-pred[b,1:],axis=1).mean()) for j,a in enumerate(indices) for b in indices[j+1:]))
    result.update(road_response_gain=gain,exit_section_coverage=coverage/len(rows),complete_road_groups=complete,
        road_groups=len(pairs),exit_lateral_mae_m=float(np.mean(exit_errors)) if exit_errors else None,
        target_exit_band_outside_fraction=float(np.mean(band_out)) if band_out else None,
        centerline_outside_case_fraction=float(np.mean(np.asarray(outside)>.05)),
        guide_output_spread_m=float(np.mean(spread)) if spread else None)
    if geometry:
        a=np.asarray(geometry_rows)
        result.update(observed_clear_fraction=float(a[:,0].mean()),
                      observed_crossing_fraction=float(a[:,1].mean()),
                      observed_mean_clearance_shortfall_m=float(a[:,2].mean()),
                      curvature_p99_p95=float(np.quantile(a[:,3],.95)),
                      joint_target_clear_fraction=float(a[:,4].mean()))
    result['by_kind']={kind:summarize(pred[ix], [rows[i] for i in ix]) for kind in sorted({r['metadata']['kind'] for r in rows})
        for ix in [[i for i,r in enumerate(rows) if r['metadata']['kind']==kind]]}
    result['by_quality']={q:summarize(pred[ix],[rows[i] for i in ix]) for q in sorted({r['metadata']['quality'] for r in rows})
        for ix in [[i for i,r in enumerate(rows) if r['metadata']['quality']==q]]}
    if 'layout' in rows[0]['metadata']:
        result['by_layout']={layout:summarize(pred[ix],[rows[i] for i in ix])
            for layout in sorted({r['metadata']['layout'] for r in rows})
            for ix in [[i for i,r in enumerate(rows) if r['metadata']['layout']==layout]]}
        for field,section in [('layout','by_layout'),('pose_name','by_pose'),('quality','by_quality'),
                              ('kind','by_kind'),('scene_type','by_scene_type')]:
            for name,metrics in result[section].items():
                keys=[k for k,md in pair_metadata.items() if md[field]==name]
                measured=[moments[k] for k in keys if k in moments]
                denom=sum(d for _,d in measured)
                metrics.update(road_groups=len(keys),complete_road_groups=len(measured),
                    road_response_gain=sum(n for n,_ in measured)/denom if denom>1e-8 else None)
    return result


def preflight(cfg):
    root=Path(cfg['data_dir']);paths={k:root/'audit'/f'{k}.jsonl' for k in ('train','val','test','train_guide_follows_road')}
    paths.update(init=Path(cfg['init_checkpoint']),old_train=Path(cfg['replay']['path']),old_val=Path(cfg['old_val_path']),
                 val_truth=root/'val_truth.json',test_truth=root/'test_truth.json',manifest=root/'manifest.json')
    if cfg.get('track_train_response'):
        paths['train_truth']=root/'train_truth.json'
    if 'data_config' in cfg:
        paths['data_config']=Path(cfg['data_config'])
    issues=[f'Missing {k}: {p}' for k,p in paths.items() if not p.is_file()]
    spec=None
    if 'data_config' in paths and paths['data_config'].is_file():
        spec=json.loads(paths['data_config'].read_text())
        v2.validate_config(spec)
    if cfg.get('architecture','v1') not in ('v1','v3','v4'):
        issues.append('Expected architecture v1, v3 or v4')
    if 'response_weight' in cfg:
        if not np.isfinite(cfg['response_weight']) or cfg['response_weight']<0:
            issues.append('Invalid response weight')
        if cfg['replay']['new_per_batch']%2:
            issues.append('Response training requires an even number of new samples')
    fingerprints={}
    if paths['init'].is_file():
        actual=sha(paths['init']);fingerprints['init']=actual
        if actual!=cfg['expected_init_sha256']:
            issues.append(f'Initialization SHA mismatch: expected {cfg["expected_init_sha256"]}, actual {actual}; same filename is not sufficient')
    if paths['manifest'].is_file():
        manifest=json.loads(paths['manifest'].read_text())
        if spec is not None:
            if manifest['config']!=spec:issues.append('Dataset config mismatch')
            for split in ('train','val','test'):
                path=root/f'{split}_truth.json'
                if path.is_file() and sha(path)!=manifest['files'].get(path.name):
                    issues.append(f'Truth changed since generation: {split}')
        for name in ('train','val','test','train_guide_follows_road'):
            if paths[name].is_file():
                actual=sha(paths[name]);fingerprints[name]=actual
                if actual!=manifest['files'].get(f'audit/{name}.jsonl'):issues.append(f'Generated data changed since generation: {name}')
    if all(paths[k].is_file() for k in ('train','val','test')):
        families={};ids={}
        for name in ('train','val','test'):
            with paths[name].open() as stream:
                rows=[json.loads(line) for line in stream if line.strip()]
            if spec is not None:
                try:
                    v2.coverage(rows,spec,name)
                except (KeyError,ValueError) as ex:
                    issues.append(f'Invalid V2 coverage: {ex}')
            if name=='train' and 'response_weight' in cfg:
                try:
                    if len(road_pairs(rows))*2<cfg['replay']['new_per_batch']:
                        issues.append('Insufficient road pairs')
                except (KeyError, ValueError) as ex:
                    issues.append(f'Invalid training pair: {ex}')
            families[name]={r['prototype_family'] for r in rows};ids[name]={r['id'] for r in rows}
            if len(ids[name])!=len(rows):issues.append(f'Duplicate sample IDs: {name}')
            del rows
        for a,b in (('train','val'),('train','test'),('val','test')):
            if families[a]&families[b] or ids[a]&ids[b]:issues.append(f'New-data split overlap: {a}/{b}')
    if cfg['replay']['old_per_batch']+cfg['replay']['new_per_batch']!=cfg['batch_size']:issues.append('Replay ratio differs from batch size')
    return dict(ready=not issues,architecture=cfg.get('architecture','v1'),issues=issues,
                paths={k:str(v) for k,v in paths.items()},fingerprints=fingerprints)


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
    paired='response_weight' in cfg  # The zero-weight control uses identical pairs.
    if paired and condition!='paired':
        raise ValueError('Response loss requires fixed-Guide paired training data')
    out=Path(cfg['output_dir'])/f'{condition}_seed{seed}'
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError('Output exists; choose a new output_dir or --resume')
    if resume and not (out/'best.pt').is_file():
        raise ValueError('Resume in the original run directory with its best.pt')
    report=preflight(cfg)
    if not report['ready']:raise ValueError(json.dumps(report,ensure_ascii=False,indent=2))
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose --device cpu explicitly only if intended')
    torch.set_num_threads(cfg.get('cpu_threads',2));device=torch.device(device)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    paths=report['paths'];train_key='train' if condition=='paired' else 'train_guide_follows_road'
    train_rows,tm=inspect(paths[train_key]);val_rows,vm=inspect(paths['val'])
    geometry = cfg.get('geometry_selection',False)
    if set(tm['families'])&set(vm['families']):raise ValueError('Train/val family leakage')
    from train import inspect_split
    old_tm=inspect_split(paths['old_train']);old_vm=inspect_split(paths['old_val'])
    old_rows=monitor_rows(paths['old_val'],cfg.get('old_monitor_per_scene'),seed)
    if set(old_tm['worlds'])&set(old_vm['worlds']):raise ValueError('Old train/validation overlap')
    if (set(tm['worlds'])|set(vm['worlds']))&(set(old_tm['worlds'])|set(old_vm['worlds'])):raise ValueError('New/old world overlap')
    new=CachedDataset(train_rows);val=CachedDataset(val_rows);old_val=CachedDataset(old_rows)
    truth=json.loads(Path(paths['val_truth']).read_text())
    if cfg.get('track_train_response'):
        # Always probe fixed-Guide pairs, even for the Guide-following control.
        probe_rows=train_rows if condition=='paired' else inspect(paths['train'])[0]
        probe=new if condition=='paired' else CachedDataset(probe_rows)
        probe_truth=json.loads(Path(paths['train_truth']).read_text())
    init=torch.load(paths['init'],map_location='cpu',weights_only=False)
    for name,current in [('train',old_tm),('val',old_vm)]:
        expected=init.get('splits',{}).get(name,{}).get('sha256')
        if expected is not None and expected!=current['sha256']:
            raise ValueError(f'Old {name} differs from initialization checkpoint split; sync the matching data')
    baseline=PathGenModel(ModelConfig(**init['config']['model']))
    baseline.load_state_dict(init['model'],strict=True)
    if report['architecture']=='v3':
        model=PathGenModelV3.from_v1(init['config']['model'],init['model'])
    elif report['architecture']=='v4':
        # Preserve the V1 control's dropout RNG stream across construction.
        with torch.random.fork_rng(devices=[]):
            model=PathGenModelV4.from_v1(init['config']['model'],init['model'])
    else:
        model=baseline
    model.to(device)
    loss_cfg=init['config'].get('loss',{});criterion=PathLoss(PathLossConfig(**loss_cfg))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=4,min_lr=1e-6)
    rp=cfg['replay']
    sampler_type=PairedReplayBatchSampler if paired else MixedReplayBatchSampler
    pair_indices=road_pairs(train_rows) if paired else None
    sampler_args={}
    if rp.get('balance_scene_kinds',False):
        if not paired:
            raise ValueError('Balanced scene kinds require paired road supervision')
        sampler_args['pair_kinds']=[train_rows[i]['metadata']['kind'] for i,_ in pair_indices]
    sampler=sampler_type(old_tm['samples'],pair_indices if paired else len(new),
                         rp['old_per_batch'],rp['new_per_batch'],rp['steps_per_epoch'],seed+9000,**sampler_args)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(ConcatDataset([ReplayDataset(paths['old_train'],rp.get('independent_transition_guides',False)),new]),batch_sampler=sampler,generator=generator,num_workers=0)
    out.mkdir(parents=True,exist_ok=True)
    provenance=dict(config=cfg,condition=condition,seed=seed,new_train=tm,new_val=vm,old_train=old_tm,old_val=old_vm,
        init_sha256=report['fingerprints']['init'],source_hashes={str(p):sha(p) for p in [Path('Model/pathgen_model_v1.py'),Path('Model/losses.py'),Path('Dataset/dataset.py')]})
    if report['architecture'] in ('v3','v4'):
        source=f"Model/pathgen_model_{report['architecture']}.py"
        provenance['source_hashes'][source]=sha(Path(source))
    if 'data_config' in paths:
        provenance['data_manifest_sha256']=sha(paths['manifest'])
    if paired:
        for name in ('scripts/urban_response.py','scripts/train_urban_road_pairs.py','Dataset/replay.py','Dataset/transition_guide.py','Scenario/build_lane_transition.py'):
            provenance['source_hashes'][name]=sha(Path(name))
        print(f"Pairs: {len(sampler.pairs)}, response weight: {cfg['response_weight']}, output: {out}",flush=True)
        if sampler.groups:
            print(f"Balanced pairs per kind each batch: {sampler.per_kind}, pools: " +
                  str({k:len(v) for k,v in sampler.groups.items()}),flush=True)
    resume_state=None
    if resume:
        resume_state=torch.load(resume,map_location='cpu',weights_only=False)
        if resume_state['provenance']!=provenance:raise ValueError('Resume provenance mismatch')
    write(out/'provenance.json',provenance)
    writer=None
    if cfg.get('tensorboard',True):
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/'tensorboard'))
    val_baseline=paired_metrics(predict(model,val,device,cfg['batch_size']),val_rows,truth,geometry=geometry)
    old_baseline=summarize(predict(model,old_val,device,cfg['batch_size']),old_rows)
    clean_old_rows=None
    if rp.get('independent_transition_guides',False):
        from Dataset.transition_guide import rebuild_transition_guide
        clean_old_rows=[rebuild_transition_guide(r) for r in old_rows]
        clean_old_val=CachedDataset(clean_old_rows)
        old_baseline['debiased_monitor']=summarize(
            predict(model,clean_old_val,device,cfg['batch_size']),clean_old_rows)
    print(f'{report["architecture"]} {condition} seed{seed} initial val_ADE={val_baseline["ade_valid_m"]:.4f}m '
          f'response={val_baseline["road_response_gain"]} old_ADE={old_baseline["ade_valid_m"]:.4f}m',flush=True)
    best=val_baseline['ade_valid_m'];best_key=selection_key(val_baseline) if geometry else (-best,);stale=0;start=1
    def payload(epoch):
        return dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            config=dict(model=asdict(model.cfg),loss=loss_cfg,max_lines=32,max_points=32),
            provenance=provenance,best_val_ade_m=best,best_selection_key=best_key,stale_epochs=stale,torch_rng=torch.get_rng_state(),
            generator_rng=generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
    if resume:
        state=resume_state
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        best=state['best_val_ade_m'];best_key=tuple(state.get('best_selection_key',(-best,)));stale=state['stale_epochs'];start=state['epoch']+1
        torch.set_rng_state(state['torch_rng']);generator.set_state(state['generator_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        torch.save(payload(0),out/'best.pt');write(out/'baseline_val.json',dict(new=val_baseline,old=old_baseline))
    for epoch in range(start,cfg['epochs']+1):
        tick=time.monotonic();sampler.set_epoch(epoch);model.train();losses=[];components=[]
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            pred=model.forward_batch(batch)
            loss=criterion(pred,batch['gt_path'],valid_mask=batch['gt_valid_mask'])['total']
            if paired:
                response=response_loss(pred,batch['gt_path'],batch['gt_valid_mask'],rp['new_per_batch'],
                                       region_balance=cfg.get('response_region_balance',False))
                components.append(torch.stack([loss.detach(),response.detach()]))
                loss=loss+cfg['response_weight']*response
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        current=paired_metrics(predict(model,val,device,cfg['batch_size']),val_rows,truth,geometry=geometry)
        old=summarize(predict(model,old_val,device,cfg['batch_size']),old_rows)
        guard=old['ade_valid_m']<=old_baseline['ade_valid_m']*(1+cfg['criteria']['old_ade_relative_increase_max'])
        metric=current['ade_valid_m']
        if not cfg.get('fixed_lr',False):scheduler.step(metric)
        key=selection_key(current) if geometry else (-metric,)
        improved=(guard or not cfg.get('enforce_old_guard',True)) and key>best_key
        if improved:best=metric;best_key=key;stale=0
        else:stale+=1
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val=current,old_val=old,guard_passed=guard,
                    lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-tick)
        if paired:
            record['path_loss'],record['response_loss']=torch.stack(components).mean(0).tolist()
            if writer:
                for key in ('path_loss','response_loss'):writer.add_scalar(key,record[key],epoch)
        probe_text=''
        if cfg.get('track_train_response'):
            train_metrics=paired_metrics(predict(model,probe,device,cfg['batch_size']),probe_rows,probe_truth)
            record['paired_train']=train_metrics
            train_gain=train_metrics['road_response_gain']
            probe_text=f' train_response={train_gain:.3f}' if train_gain is not None else ' train_response=missing'
            record['seconds']=time.monotonic()-tick
            if writer and train_gain is not None:writer.add_scalar('train_response_gain',train_gain,epoch)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        torch.save(payload(epoch),out/'last.pt')
        if improved:torch.save(payload(epoch),out/'best.pt')
        gain=current['road_response_gain'];gain_text=f'{gain:.3f}' if gain is not None else 'missing'
        print(f'{condition} seed{seed} epoch {epoch}/{cfg["epochs"]} loss={record["loss"]:.5f} val_ADE={metric:.4f}m response={gain_text}{probe_text} old_ADE={old["ade_valid_m"]:.4f}m lr={record["lr"]:.2g} time={record["seconds"]:.1f}s'+(' [best]' if improved else '')+(' [old guard exceeded; monitor only]' if not guard and not cfg.get('enforce_old_guard',True) else ' [old guard rejected]' if not guard else ''),flush=True)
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
    if clean_old_rows is not None:
        after_old['debiased_monitor']=summarize(
            predict(model,clean_old_val,device,cfg['batch_size']),clean_old_rows)
    result=paired_metrics(after,test_rows,test_truth,geometry=geometry);empty_result=paired_metrics(empty,test_rows,test_truth,geometry=geometry)
    # Always compare with the original V1.
    baseline.load_state_dict(init['model'],strict=True)
    before=predict(baseline.to(device),test,device,cfg['batch_size'])
    baseline_metrics=paired_metrics(before,test_rows,test_truth,geometry=geometry)
    write(out/'summary.json',dict(architecture=report['architecture'],condition=condition,seed=seed,best_epoch=selected['epoch'],baseline=baseline_metrics,
        selected=result,empty_bev=empty_result,old_baseline=old_baseline,old_selected=after_old,
        criteria=cfg['criteria'],old_guard_enforced=cfg.get('enforce_old_guard',True),old_monitor_samples=len(old_rows),selection_policy='joint_target_clearance_then_response' if geometry else 'ade',passes_registered_criteria=registered_success(result,baseline_metrics,after_old,old_baseline,cfg['criteria']),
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
    p.add_argument('--v1-control',action='store_true',help='Use V1 with the same data and budget in a separate output directory')
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    if a.v1_control:
        if cfg.get('architecture') not in ('v3','v4'):p.error('--v1-control requires a V3 or V4 config')
        cfg['architecture']='v1'
        cfg['output_dir']=cfg['output_dir']+'_v1_control'
    if a.check_only:
        result=preflight(cfg);print(json.dumps(result,ensure_ascii=False,indent=2));sys.exit(0 if result['ready'] else 2)
    run(cfg,a.condition,a.seed,a.device or cfg['device'],a.resume)
