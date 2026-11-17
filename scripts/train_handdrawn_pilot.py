"""Isolated pretrained small-data pilot. Not launched automatically by generation.
Uses existing model and PathLoss; masks only extrapolated GT coordinates.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset,ConcatDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from Dataset.dataset import encode_sample
from Dataset.replay import ReplayDataset,MixedReplayBatchSampler
from infer import prepare_sample
from Model.pathgen_model_v1 import PathGenModel,ModelConfig
from Model.losses import PathLoss,PathLossConfig


def inspect(path):
    p=Path(path);rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows,dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        worlds=sorted({r['world_id'] for r in rows}),families=sorted({r.get('prototype_family',r['world_id']) for r in rows}),samples=len(rows))

class CachedDataset(Dataset):
    def __init__(self,rows):
        self.rows=rows;self.encoded=[]
        for row in rows:
            item=encode_sample(prepare_sample(row),32,32)
            item['gt_valid_mask']=torch.tensor(row.get('gt_valid_mask',[True]*81),dtype=torch.bool)
            self.encoded.append(item)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.encoded[index]


def training_dataset(dataset,cfg):
    repeat=cfg.get('train_repeat',1)
    if isinstance(repeat,bool) or not isinstance(repeat,int) or repeat<1:
        raise ValueError('train_repeat must be a positive integer')
    return dataset if repeat==1 else ConcatDataset([dataset]*repeat)


def epoch_learning_rate(cfg,epoch):
    schedule=cfg.get('learning_rate_by_epoch')
    if schedule is None:return None
    if len(schedule)!=cfg['epochs'] or not all(np.isfinite(v) and v>0 for v in schedule):
        raise ValueError('learning_rate_by_epoch needs one positive finite LR per epoch')
    return float(schedule[epoch-1])


def selection_guard_passes(current,baseline,relative_increase):
    if not all(np.isfinite(v) for v in (current,baseline,relative_increase)) or min(current,baseline,relative_increase)<0:
        raise ValueError('Guard ADEs and relative tolerance must be finite nonnegative')
    return current<=baseline*(1+relative_increase)


def summarize(predictions,rows):
    pred=np.asarray(predictions);gt=np.asarray([r['gt_path'] for r in rows]);guide=np.asarray([r['reference_line'] for r in rows])
    valid=np.array([r.get('gt_valid_mask',[True]*81) for r in rows],bool);valid[:,0]=False
    distance=np.linalg.norm(pred-gt,axis=-1);gd=np.linalg.norm(guide-gt,axis=-1)
    ade=(distance*valid).sum(1)/valid.sum(1);gade=(gd*valid).sum(1)/valid.sum(1)
    last=np.where(valid,np.arange(81),-1).max(1);end=distance[np.arange(len(rows)),last]
    def group(indices):
        return dict(samples=len(indices),ade_valid_m=float(ade[indices].mean()),
            guide_ade_valid_m=float(gade[indices].mean()),last_valid_point_error_m=float(end[indices].mean()),
            fraction_better_than_guide=float((ade[indices]<gade[indices]).mean()))
    result=group(np.arange(len(rows)))
    result['by_prototype']={k:group([i for i,r in enumerate(rows) if r['prototype_id']==k]) for k in sorted({r['prototype_id'] for r in rows})} if all('prototype_id' in r for r in rows) else {}
    pose=lambda r:str(r.get('pose_distance_m',r.get('metadata',{}).get('pose_name','unknown')))
    result['by_pose']={k:group([i for i,r in enumerate(rows) if pose(r)==k]) for k in sorted({pose(r) for r in rows})}
    if any('scene_type' in r.get('metadata',{}) for r in rows):
        scene=lambda r:r.get('metadata',{}).get('scene_type','unknown')
        result['by_scene_type']={k:group([i for i,r in enumerate(rows) if scene(r)==k]) for k in sorted({scene(r) for r in rows})}
    result['metric_scope']='ADE excludes station0 and GT points masked invalid; absent masks mean all supplied GT points valid. Endpoint is last valid point, not necessarily80m FDE.'
    return result


def predict(model,dataset,device,batch_size,empty_bev=False):
    model.eval();parts=[]
    with torch.no_grad():
        for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
            batch={k:v.to(device) for k,v in batch.items()}
            if empty_bev:
                for key in ('bev_points','point_mask','polyline_mask','polyline_attr'):batch[key]=torch.zeros_like(batch[key])
            parts.append(model.forward_batch(batch).cpu().numpy())
    return np.concatenate(parts)


def evaluate(model,datasets,device,batch_size,output,label,empty=True,empty_groups=None):
    output.mkdir(parents=True,exist_ok=True);result={};arrays={}
    for split,ds in datasets.items():
        p=predict(model,ds,device,batch_size);result[split]=summarize(p,ds.rows);arrays[split]=p
        if empty and (empty_groups is None or split in empty_groups):
            q=predict(model,ds,device,batch_size,True);result[split]['empty_bev']=summarize(q,ds.rows);arrays[split+'_empty_bev']=q
    np.savez_compressed(output/f'{label}_predictions.npz',**arrays)
    (output/f'{label}_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result,arrays


def comparison_plot(rows,before,after,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    fig,axes=plt.subplots(2,4,figsize=(18,12),layout='constrained')
    for k,ax in zip(sorted({r['prototype_id'] for r in rows}),axes.flat):
        i=next(i for i,r in enumerate(rows) if r['prototype_id']==k and r['pose_distance_m']==0 and r['guide_variant']==1)
        r=rows[i]
        for field in ('lane_markings','road_boundaries','stop_lines','crosswalks'):
            for o in r[field]:
                p=np.asarray(o['points']);ax.plot(-p[:,1],p[:,0],c='#9aa6b2',lw=.7)
        for p,color,label in [(r['gt_path'],'#138a55','GT'),(r['reference_line'],'#df9a21','Guide'),(before[i],'#8d69ba','微调前'),(after[i],'#e4474f','微调后')]:
            p=np.asarray(p);ax.plot(-p[:,1],p[:,0],c=color,lw=1.4,label=label)
        ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_title(f'原型{k} / 原位 / Guide 01'+('（留出）' if k=='07' else '（训练原型）'))
    axes.flat[-1].axis('off');fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(destination,dpi=140);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/train_handdrawn_pose_pilot_v1.json')
    ap.add_argument('--device',choices=['cpu','cuda']);ap.add_argument('--resume',type=Path);ap.add_argument('--evaluate-only',action='store_true');ap.add_argument('--checkpoint',type=Path)
    args=ap.parse_args()
    if args.checkpoint and not args.evaluate_only:raise ValueError('--checkpoint is for --evaluate-only; set init_checkpoint in config for fine-tuning')
    cfg=json.loads(args.config.read_text());device=torch.device(args.device or cfg['device'])
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Fix CUDA first, or explicitly use --device cpu.')
    torch.set_num_threads(cfg.get('cpu_threads',1));random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if device.type=='cuda':torch.cuda.manual_seed_all(cfg['seed'])
    train_rows,tm=inspect(cfg['train_path']);val_rows,vm=inspect(cfg['val_path']);splits={'train':tm,'val':vm}
    if set(tm['families'])&set(vm['families']) or set(tm['worlds'])&set(vm['worlds']):raise ValueError('Prototype leakage')
    datasets={'train':CachedDataset(train_rows),'val':CachedDataset(val_rows)}
    extra_manifests={}
    for name,path in cfg.get('evaluation_groups',{}).items():
        if name in datasets:raise ValueError('Reserved evaluation group name')
        extra_rows,extra_manifest=inspect(path)
        if not set(extra_manifest['worlds'])<=set(vm['worlds']):raise ValueError('Evaluation group must only contain held-out worlds')
        if set(extra_manifest['families'])&set(tm['families']):raise ValueError('Evaluation group overlaps training family')
        datasets[name]=CachedDataset(extra_rows);extra_manifests[name]=extra_manifest
    replay_pool=None;replay_sampler=None;replay_manifest=None
    if cfg.get('replay'):
        from train import inspect_split
        rp=cfg['replay'];replay_manifest=inspect_split(rp['path'])
        if set(replay_manifest['worlds'])&(set(tm['worlds'])|set(vm['worlds'])):raise ValueError('Old replay shares custom train/validation world IDs')
        if rp['old_per_batch']+rp['new_per_batch']!=cfg['batch_size']:raise ValueError('Replay ratio does not match batch_size')
        if cfg.get('train_repeat',1)!=1:raise ValueError('Replay already specifies per-epoch draws; do not add train_repeat')
        replay_pool=ReplayDataset(rp['path'])
        splits['replay']=replay_manifest;splits['replay_sampling']=rp
    for name,path in cfg.get('external_evaluation_groups',{}).items():
        if name in datasets:raise ValueError('Repeated evaluation group name')
        extra_rows,extra_manifest=inspect(path)
        forbidden=set(tm['worlds'])|set(replay_manifest['worlds'] if replay_manifest else [])
        if set(extra_manifest['worlds'])&forbidden:raise ValueError('External evaluation overlaps training worlds')
        datasets[name]=CachedDataset(extra_rows);extra_manifests[name]=extra_manifest
    if extra_manifests:splits['evaluation_groups']=extra_manifests
    guard=cfg.get('selection_guard')
    if guard and guard['group'] not in datasets:raise ValueError('Selection guard group missing')
    empty_groups=cfg.get('empty_bev_groups')
    epoch_learning_rate(cfg,1)
    all_dataset=CachedDataset(train_rows+val_rows)
    init_path=Path(cfg['init_checkpoint']);saved=torch.load(args.resume or args.checkpoint or init_path,map_location='cpu',weights_only=False)
    model=PathGenModel(ModelConfig(**saved['config']['model'])).to(device);model.load_state_dict(saved['model'],strict=True)
    out=Path(cfg['output_dir'])
    if args.evaluate_only:
        if args.checkpoint is None:raise ValueError('--checkpoint required for evaluation-only')
        evalout=out/('eval_'+time.strftime('%Y%m%d_%H%M%S'))
        metrics,_=evaluate(model,datasets,device,cfg['batch_size'],evalout,'checkpoint',empty_groups=empty_groups)
        print(json.dumps(metrics,ensure_ascii=False,indent=2));return
    if out.exists() and any(out.iterdir()) and not args.resume:raise ValueError('Output exists; use new output_dir or --resume last.pt')
    out.mkdir(parents=True,exist_ok=True)
    cfg_save=copy.deepcopy(cfg);cfg_save.update(model=saved['config']['model'],max_lines=32,max_points=32,loss=saved['config'].get('loss',{}))
    (out/'config.json').write_text(json.dumps(cfg_save,indent=2)+'\n');(out/'data_manifest.json').write_text(json.dumps(splits,indent=2)+'\n')
    initial_baseline=torch.load(init_path,map_location='cpu',weights_only=False)
    original=copy.deepcopy(model);original.load_state_dict(initial_baseline['model']);
    baseline,b_arrays=evaluate(original,datasets,device,cfg['batch_size'],out,'baseline',empty_groups=empty_groups)
    before_all=predict(original,all_dataset,device,cfg['batch_size']);del original
    print('Baseline train/heldout ADE:',baseline['train']['ade_valid_m'],baseline['val']['ade_valid_m'],flush=True)
    if 'old_val' in baseline:print('Baseline old validation ADE:',baseline['old_val']['ade_valid_m'],flush=True)
    criterion=PathLoss(PathLossConfig(**cfg_save['loss']))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=4,min_lr=1e-6)
    best=baseline['val']['ade_valid_m'];stale=0;start=1;generator=torch.Generator().manual_seed(cfg['seed'])
    provenance=dict(init_checkpoint=str(init_path.resolve()),init_sha256=hashlib.sha256(init_path.read_bytes()).hexdigest(),gt_extension_supervised=False)
    def payload(epoch):
        return dict(epoch=epoch,config=cfg_save,splits=splits,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            best_val_ade_m=best,stale_epochs=stale,provenance=provenance,torch_rng=torch.get_rng_state(),loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
    if args.resume:
        if saved['splits']!=splits:raise ValueError('Resume split fingerprint differs')
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        best=saved['best_val_ade_m'];stale=saved['stale_epochs'];start=saved['epoch']+1
        torch.set_rng_state(saved['torch_rng']);generator.set_state(saved['loader_rng'])
        if device.type=='cuda' and saved['cuda_rng'] is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
    else:
        # Keep baseline itself eligible: if fine-tuning never improves held-out
        # ADE, best.pt remains epoch 0 rather than publishing a worse checkpoint.
        torch.save(payload(0),out/'best.pt')
    if replay_pool is not None:
        rp=cfg['replay'];effective_train=ConcatDataset([replay_pool,datasets['train']])
        replay_sampler=MixedReplayBatchSampler(len(replay_pool),len(datasets['train']),rp['old_per_batch'],rp['new_per_batch'],rp['steps_per_epoch'],rp['seed'])
        loader=DataLoader(effective_train,batch_sampler=replay_sampler,generator=generator,num_workers=0)
        epoch_rows=len(loader)*cfg['batch_size']
        print(f'Replay pool={len(replay_pool)}; every batch old/new={rp["old_per_batch"]}/{rp["new_per_batch"]}',flush=True)
    else:
        effective_train=training_dataset(datasets['train'],cfg)
        loader=DataLoader(effective_train,batch_size=cfg['batch_size'],shuffle=True,generator=generator,num_workers=0)
        epoch_rows=len(effective_train)
    print(f'Train custom unique={len(datasets["train"])} effective/epoch={epoch_rows} steps/epoch={len(loader)}; custom val={len(datasets["val"])}',flush=True)
    for epoch in range(start,cfg['epochs']+1):
        tick=time.monotonic()
        if replay_sampler is not None:replay_sampler.set_epoch(epoch)
        scheduled_lr=epoch_learning_rate(cfg,epoch)
        if scheduled_lr is not None:
            for group in optimizer.param_groups:group['lr']=scheduled_lr
        learning_rate_used=optimizer.param_groups[0]['lr']
        model.train();losses=[]
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            pred=model.forward_batch(batch);loss=criterion(pred,batch['gt_path'],valid_mask=batch['gt_valid_mask'])['total']
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        valpred=predict(model,datasets['val'],device,cfg['batch_size']);val=summarize(valpred,val_rows);metric=val['ade_valid_m']
        if scheduled_lr is None:scheduler.step(metric)
        guard_ade=None;guard_ok=True
        if guard:
            gpred=predict(model,datasets[guard['group']],device,cfg['batch_size'])
            guard_ade=summarize(gpred,datasets[guard['group']].rows)['ade_valid_m']
            guard_limit=baseline[guard['group']]['ade_valid_m']*(1+guard['max_relative_ade_increase'])
            guard_ok=selection_guard_passes(guard_ade,baseline[guard['group']]['ade_valid_m'],guard['max_relative_ade_increase'])
        improved=metric<best and guard_ok
        if improved:best=metric;stale=0
        else:stale+=1
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val_ade_valid_m=metric,best_val_ade_valid_m=best,lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-tick,learning_rate_used=learning_rate_used,optimizer_steps=len(loader),total_optimizer_steps=epoch*len(loader),guard_ade_valid_m=guard_ade,guard_passed=guard_ok)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        torch.save(payload(epoch),out/'last.pt')
        if improved:torch.save(payload(epoch),out/'best.pt')
        if epoch in cfg.get('checkpoint_epochs',[]):torch.save(payload(epoch),out/f'epoch_{epoch:03d}.pt')
        print(f'epoch {epoch}/{cfg["epochs"]} loss={record["loss"]:.5f} heldout_ADE={metric:.4f}m time={record["seconds"]:.1f}s'+(' [best]' if improved else '')+(f' old_val={guard_ade:.4f}m'+(' [guard rejected]' if not guard_ok else '') if guard_ade is not None else ''),flush=True)
        if cfg['early_stop_patience']>0 and stale>=cfg['early_stop_patience']:break
    last_metrics,_=evaluate(model,datasets,device,cfg['batch_size'],out,'last',empty_groups=empty_groups)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model'])
    after,a_arrays=evaluate(model,datasets,device,cfg['batch_size'],out,'best',empty_groups=empty_groups)
    after_all=predict(model,all_dataset,device,cfg['batch_size']);comparison_plot(all_dataset.rows,before_all,after_all,out/'comparison.png')
    fixed_epoch_metrics={}
    for epoch in cfg.get('checkpoint_epochs',[]):
        path=out/f'epoch_{epoch:03d}.pt'
        if not path.exists():continue
        snapshot=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(snapshot['model'])
        fixed_epoch_metrics[str(epoch)],_=evaluate(model,datasets,device,cfg['batch_size'],out,f'epoch_{epoch:03d}',empty_groups=empty_groups)
    model.load_state_dict(selected['model'])
    result=dict(best_epoch=selected['epoch'],baseline=baseline,after=after,last_epoch_metrics=last_metrics,fixed_epoch_metrics=fixed_epoch_metrics,
        limitations=[f'{len(train_rows)} unique train / {len(val_rows)} primary held-out; only one held-out prototype; not broad generalization.',
                     ('Synthetic training poses remain assumptions; extrapolated GT points excluded.' if any(r['pose_distance_m']!=0 for r in train_rows) else 'Training and primary validation use zero poses only; auxiliary evaluation can include synthetic poses.'),
                     'No automatic claim of curb/vehicle collision repair from ADE alone.'])
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(best_epoch=selected['epoch'],baseline_train=baseline['train']['ade_valid_m'],after_train=after['train']['ade_valid_m'],
        baseline_heldout=baseline['val']['ade_valid_m'],after_heldout=after['val']['ade_valid_m'],
        last_train=last_metrics['train']['ade_valid_m'],last_heldout=last_metrics['val']['ade_valid_m']),indent=2))
    if 'old_val' in baseline:
        print('Old validation ADE baseline/best/last:',baseline['old_val']['ade_valid_m'],after['old_val']['ade_valid_m'],last_metrics['old_val']['ade_valid_m'])
    print('Results:',out)

if __name__=='__main__':main()
