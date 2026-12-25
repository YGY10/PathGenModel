"""Offline mixed real-NLopt teacher adaptation. No deployment or real driving GT.

Split by whole recording; select checkpoint exclusively on real validation.
Real targets are vetted same-cycle NLopt reference lines, with valid stations.
"""
from __future__ import annotations
import argparse,json,random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from Dataset.dataset import encode_sample
from Model.losses import PathLoss,PathLossConfig
from Model.clearance_loss import observed_clearance_loss
from evaluate import load_model
from scripts.urban_response import road_pairs,response_loss
from scripts.train_handdrawn_pilot import CachedDataset,predict
from scripts.train_urban_road_pairs import observed_geometry,paired_metrics
from scripts.build_urban_road_pairs import sha,write


def manifest_sample_path(manifest_path, entry):
    path=Path(entry["file"])
    # Older manifests recorded the original machine's absolute path.
    # Prefer the restored sibling and still verify its original SHA256.
    if path.is_absolute():
        sibling=Path(manifest_path).parent/path.name
        if sibling.is_file():
            return sibling
    return path


def load_real(cfg):
    rows={}
    for file in sorted(Path(cfg['real_replay_root']).glob('*/vetted.jsonl')):
        for line in file.open():
            row=json.loads(line)
            rows.setdefault((row['source_recording'],row['bev_stamp']),row)
    for line in Path(cfg['older_vetted']).open():
        row=json.loads(line)
        if row['clip'] not in cfg['older_train_clips']:continue
        # These two earlier clips are from the same Dec02 09:12 recording,
        # not the two later Dec02 recordings in the replay corpus.
        row['source_recording']=cfg['older_recording']
        rows.setdefault((row['source_recording'],row['bev_stamp']),row)
    logged_keys=set()
    for manifest_path in cfg.get("additional_real_manifests",[]):
        manifest=json.loads(Path(manifest_path).read_text())
        if manifest["schema"]!="logged-real-reference-v1":raise ValueError("Unsupported real manifest")
        for split,entry in manifest["splits"].items():
            f=manifest_sample_path(manifest_path,entry)
            if sha(f)!=entry["sha256"]:raise ValueError(f"Real corpus hash mismatch: {f}")
            if entry["recording"] not in cfg["recording_split"][split]:raise ValueError("Manifest split mismatch")
            for line in f.open():
                row=json.loads(line)
                key=(row["source_recording"],row["bev_stamp"])
                if row["source_recording"]!=entry["recording"] or row["event_id"]!=entry["event"] or key in rows:
                    raise ValueError("Invalid/duplicate logged reference")
                if row["nlopt_source"]!="same_cycle_ssm_log_verified" or row["teacher_validation"]["scheme"]!="logged_v3_raw_geometry_v1":
                    raise ValueError("Unvetted logged reference")
                rows[key]=row;logged_keys.add(key)
    sets={k:[] for k in ('train','val','test')}
    assignment={r:k for k,rr in cfg['recording_split'].items() for r in rr}
    assert len(assignment)==sum(map(len,cfg['recording_split'].values()))
    for (recording,_),row in sorted(rows.items()):
        if recording not in assignment:raise ValueError(f'Unassigned recording: {recording}')
        if not row['nlopt_ok'] or (row['nlopt_source']!='same_cycle_ssm_capture' and (recording,row['bev_stamp']) not in logged_keys):raise ValueError('Unvetted teacher')
        keep=np.asarray(row['target_mask'],bool);n=int(keep.sum())
        if n<77 or not keep[:n].all() or keep[n:].any():raise ValueError('Invalid teacher support')
        sets[assignment[recording]].append(row)
    return sets


def real_dataset(rows):
    result=[]
    for row in rows:
        item=encode_sample(row)
        item['gt_valid_mask']=torch.tensor(row['target_mask'],dtype=torch.bool)
        result.append(item)
    return result


def batch(data,ids):
    return {k:torch.stack([data[i][k] for i in ids]) for k in data[0]}


def real_metrics(model,rows,data,batch_size):
    pred=predict(model,data,'cpu',batch_size)
    cases=[]
    for p,r in zip(pred,rows):
        n=sum(r['target_mask']);p=p[:n]
        short,cross,_=observed_geometry(p,r)
        cases.append(dict(recording=r['source_recording'],stamp=r['bev_stamp'],nav=r['navigation'],
                          short_m=float(short),cross=bool(cross),
                          teacher_ade_m=float(np.linalg.norm(p[1:]-np.asarray(r['gt_path'])[1:n],axis=1).mean())))
    def sm(z):
        if not z:return None
        return dict(n=len(z),clear=sum(x['short_m']<=.002 for x in z),cross=sum(x['cross'] for x in z),
                    mean_def=float(np.mean([x['short_m'] for x in z])),
                    teacher_ade_m=float(np.mean([x['teacher_ade_m'] for x in z])))
    return dict(all=sm(cases),by_nav={k:sm([r for r in cases if r['nav']==k]) for k in ('left','right','straight')},
                by_recording={k:sm([r for r in cases if r['recording']==k]) for k in sorted({x['recording'] for x in cases})},
                cases=cases)


def rank(m):
    a=m['all'];return (a['clear'],-a['cross'],-a['mean_def'],-a['teacher_ade_m'])


def run(cfg):
    torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed'])
    rng=random.Random(cfg['seed']);sets=load_real(cfg)
    real={k:real_dataset(v) for k,v in sets.items()}
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=False)
    files=[*sorted(Path(cfg['real_replay_root']).glob('*/vetted.jsonl')),Path(cfg['older_vetted']),Path(cfg['synthetic_train']),Path(cfg['init_checkpoint'])]
    for manifest_path in cfg.get("additional_real_manifests",[]):
        mf=Path(manifest_path);files.append(mf)
        files.extend(manifest_sample_path(mf,entry) for entry in json.loads(mf.read_text())["splits"].values())
    summary={k:dict(rows=len(v),recordings=sorted({x['source_recording'] for x in v}),
                nav={nav:sum(x['navigation']==nav for x in v) for nav in ('left','right','straight')}) for k,v in sets.items()}
    print('SPLITS',json.dumps(summary),flush=True)
    write(out/'protocol.json',dict(config=cfg,splits=summary,files={str(p):sha(p) for p in files},
              source_hashes={p:sha(Path(p)) for p in ('scripts/train_real_reference_pilot.py','Model/pathgen_model_v1.py','Model/losses.py','Model/clearance_loss.py','scripts/urban_response.py')},
              limitations=['NLopt-success filtered historical data; not a new blind road test. Fixed origin is a model limitation. No production replacement.', ('Independent left-turn validation recording, previously inspected; not a blind test.' if cfg.get('additional_real_manifests') else 'Left-turn real validation absent.')]))
    train_rows=[json.loads(l) for l in Path(cfg['synthetic_train']).open()]
    synth=CachedDataset(train_rows);pairs=defaultdict(list)
    for lo,hi in road_pairs(train_rows):pairs[train_rows[lo]['metadata']['kind']].append((lo,hi))
    by_nav=defaultdict(list)
    for i,row in enumerate(sets['train']):by_nav[row['navigation']].append(i)
    kinds=sorted(pairs);navs=['left','right','straight']
    assert all(by_nav[n] for n in navs)
    model,ck=load_model(Path(cfg['init_checkpoint']),'cpu')
    assert not hasattr(model,'segment_fusion'), 'Use V1 for this diagnostic'
    criterion=PathLoss(PathLossConfig(**ck['config']['loss']))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    baseline=real_metrics(model,sets['val'],real['val'],16);best=rank(baseline);best_step=0
    print('BASELINE',baseline['all'],flush=True)
    torch.save(dict(config=ck['config'],model=model.state_dict(),epoch=0),out/'best.pt')
    write(out/'baseline_val.json',baseline)
    for step in range(1,cfg['steps']+1):
        model.train()
        # Four complete synthetic pairs from rotating kinds, and eight real
        # rows balanced across navigation commands instead of clip length.
        chosen=[rng.choice(pairs[kinds[(step*4+j)%len(kinds)]]) for j in range(4)]
        sx=batch(synth,[i for pair in chosen for i in pair])
        can=[navs[(step+j)%3] for j in range(8)]
        rid=[]
        for nav in navs:rid.extend(rng.sample(by_nav[nav],can.count(nav)))
        rng.shuffle(rid);rx=batch(real['train'],rid)
        sy=model.forward_batch(sx);ry=model.forward_batch(rx)
        sl=criterion(sy,sx['gt_path'],valid_mask=sx['gt_valid_mask'])['total']
        sl=sl+.5*response_loss(sy,sx['gt_path'],sx['gt_valid_mask'],8,region_balance=True)
        # NLopt reference need not start at ego. Preserve the valid support
        # while reducing near-origin position supervision, not forcing a fake 0.
        valid=rx['gt_valid_mask'].clone();valid[:,0]=False
        weights=((torch.arange(81,dtype=ry.dtype)-1)/4).clamp(0,1)[None].expand_as(valid)
        rl=criterion(ry,rx['gt_path'],valid_mask=valid,point_weight=weights)['total']
        loss=sl+cfg['real_weight']*rl
        if cfg.get('real_clearance_weight',0)>0:
            loss=loss+cfg['real_clearance_weight']*observed_clearance_loss(ry,rx,valid)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%cfg['eval_every']==0 or step==cfg['steps']:
            val=real_metrics(model,sets['val'],real['val'],16)
            print('STEP',step,'loss',float(loss.detach()),'VAL',val['all'],flush=True)
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,val=val['all'],by_nav=val['by_nav']))+'\n')
            if rank(val)>best:
                best=rank(val);best_step=step
                torch.save(dict(config=ck['config'],model=model.state_dict(),epoch=step),out/'best.pt')
    # Holdout is used only after selecting on validation.
    initial,_=load_model(Path(cfg['init_checkpoint']),'cpu')
    chosen,_=load_model(out/'best.pt','cpu')
    a=real_metrics(initial,sets['test'],real['test'],16);b=real_metrics(chosen,sets['test'],real['test'],16)
    print('TEST',best_step,a['all'],b['all'],flush=True)
    write(out/'summary.json',dict(best_step=best_step,baseline=a,selected=b))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    run(json.loads(p.parse_args().config.read_text()))
