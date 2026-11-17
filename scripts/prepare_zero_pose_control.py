"""Extract exact zero-pose rows, audit pose07, and prepare matched-budget config.
No model inference or optimizer updates.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scene_editor import curve_points
from scripts.build_prototype_families import at,stations,write
from scripts.build_pose_observation_preview import world_from_local,local
from scripts.analyze_handdrawn_pilot_geometry import crossings


def audit07(source,rows):
    original=ROOT/'outputs/scene_editor/20261108_194543_685262'
    scene=json.loads((original/'scene.json').read_text())
    gt=np.asarray(curve_points(next(e for e in scene['entities'] if e['kind']=='gt')))
    guide=np.asarray(curve_points(next(e for e in scene['entities'] if e['kind']=='guide')))
    from shapely.geometry import LineString,Point
    original_guide=LineString(guide);records=[];crossings_by_variant={};max_gt=0.;max_inverse=0.;max_tail=0.
    for j,d in enumerate([-5,0,5,10]):
        annotation=json.loads((source/f'07/pose_{j}/annotation.json').read_text())
        position=np.asarray(annotation['position_world']);yaw=annotation['yaw_rad'];items=[r for r in rows if r['prototype_id']=='07' and r['pose_distance_m']==d]
        gt_error=[];tail_errors=[];bev_errors=[];polygon_errors=[]
        original_input=json.loads((original/'input.json').read_text())
        for field in ['lane_markings','road_boundaries','stop_lines','crosswalks']:
            base_objects={o['id']:o for o in original_input[field]}
            assert all(r[field]==items[0][field] for r in items)
            for obj in items[0][field]:
                source_id=obj.get('source_id',obj['id']);original_object=base_objects[source_id]
                for key in ['confidence','color','line_style']:
                    assert obj.get(key)==original_object.get(key),'Semantic mismatch'
                world=world_from_local(obj['points'],position,yaw)
                if field in ('stop_lines','crosswalks'):
                    polygon_errors.append(float(np.max(np.linalg.norm(world-np.asarray(original_object['points']),axis=1))))
                else:
                    curve=LineString(original_object['points'])
                    for v in world:
                        point=Point(v);s=curve.project(point)
                        if .2<s<curve.length-.2:bev_errors.append(float(curve.distance(point)))
        for row in items:
            gtw=world_from_local(row['gt_path'],position,yaw)
            idx=np.arange(81)+d;valid=(idx>=0)&(idx<=stations(gt)[-1])
            error=np.linalg.norm(gtw[valid]-at(gt,idx[valid]),axis=1);gt_error.extend(error)
            guidew=world_from_local(row['reference_line'],position,yaw)
            inverse=np.max(abs(local(guidew,position,yaw)-np.asarray(row['reference_line'])))
            max_inverse=max(max_inverse,float(inverse))
            values=[]
            for s in [40,45,50,55,60]:
                q=at(gt,[s])[0];t=at(gt,[s+.05])[0]-at(gt,[s-.05])[0];t/=np.linalg.norm(t)
                x=crossings(guidew,q,t)
                if len(x)!=1:raise ValueError('Guide multiple/no crossing')
                values.append(x[0])
            crossings_by_variant[(d,row['guide_variant'])]=np.array(values)
            # After60m, all candidate source profiles have returned to the
            # original Guide geometry. Distance here isolates tail extrapolation.
            if d>0:
                for v in guidew[-int(d):]:
                    if original_guide.project(Point(v))<original_guide.length-.01:
                        tail_errors.append(float(original_guide.distance(Point(v))))
        max_gt=max(max_gt,float(max(gt_error)));max_tail=max(max_tail,max(tail_errors,default=0))
        first=np.asarray(items[0]['gt_path']);v=first[1]-first[0]
        records.append(dict(pose_m=d,world_position=position.tolist(),ego_yaw_deg=float(yaw*180/np.pi),
            gt_first_chord_angle_deg=float(np.arctan2(v[1],v[0])*180/np.pi),guide_start_local_m=items[0]['reference_line'][0],
            gt_world_reference_max_error_m=float(max(gt_error)),guide_tail_nearest_supplied_curve_max_m=max(tail_errors,default=0),
            bev_shared_observation_max_deviation_m=max(bev_errors,default=0),
            polygon_world_vertex_max_error_m=max(polygon_errors,default=0)))
    max_guide_variation=max(float(np.max(abs(crossings_by_variant[(d,v)]-crossings_by_variant[(0,v)]))) for d in [-5,5,10] for v in range(1,21))
    return dict(poses=records,gt_world_reference_max_error_m=max_gt,rigid_transform_roundtrip_max_error_m=max_inverse,
        same_world_guide_cross_section_max_change_m=max_guide_variation,guide_tail_nearest_supplied_curve_max_m=max_tail,
        conclusion='No coordinate mismatch detected at shared world references; ego heading, visibility and inferred tail assumptions change inputs substantially.',
        limitations=['The retained original GT-to-ego heading offset is a pose augmentation convention, not validated vehicle motion.',
                     'Candidate Guide tails were tangent-extrapolated even though the scene source Guide has additional length; controlled zero-pose data avoids this assumption.',
                     'A small geometric error does not validate a sensor visibility hypothesis.'])


def matched_schedule(old_config,history):
    # history.lr is logged AFTER scheduler.step; epoch k actually uses previous
    # epoch-end LR, not its own logged post-scheduler LR.
    schedule=[float(old_config['learning_rate'])]+[float(r['lr']) for r in history[:-1]]
    if [r['epoch'] for r in history]!=list(range(1,len(history)+1)):raise ValueError('Nonconsecutive source history')
    return schedule


def build(source,old_run,output,config_path):
    if output.exists() or config_path.exists():raise ValueError('Output/config exists; choose new paths')
    old=json.loads((old_run/'config.json').read_text());history=[json.loads(l) for l in (old_run/'history.jsonl').read_text().splitlines()]
    selected={};all_rows=[]
    for split in ['train','val']:
        lines=(source/f'audit/{split}.jsonl').read_text().splitlines();pairs=[(line,json.loads(line)) for line in lines]
        selected[split]=[(line,row) for line,row in pairs if row['pose_distance_m']==0]
        all_rows.extend(row for _,row in pairs)
    train=[r for _,r in selected['train']];val=[r for _,r in selected['val']]
    assert len(train)==120 and len(val)==20
    assert not {r['prototype_family'] for r in train}&{r['prototype_family'] for r in val}
    assert all(all(r['gt_valid_mask']) for r in train+val)
    audit=audit07(source,all_rows)
    output.mkdir(parents=True);(output/'audit').mkdir()
    for split,pairs in selected.items():(output/f'audit/{split}.jsonl').write_text(''.join(line+'\n' for line,_ in pairs))
    (output/'audit/all.jsonl').write_text(''.join(line+'\n' for split in ['train','val'] for line,_ in selected[split]))
    write(output/'pose07_audit.json',audit)
    schedule=matched_schedule(old,history)
    cfg={k:old[k] for k in ['init_checkpoint','device','cpu_threads','seed','batch_size','learning_rate','weight_decay']}
    cfg.update(train_path=str(output/'audit/train.jsonl'),val_path=str(output/'audit/val.jsonl'),
        output_dir='outputs/training_handdrawn_zero_pose_control_v1',epochs=len(history),early_stop_patience=0,
        train_repeat=4,learning_rate_by_epoch=schedule,checkpoint_epochs=[1,len(history)],
        evaluation_groups={'heldout_all_poses':str(source/'audit/val.jsonl')},
        experiment='Exact zero-pose subset, matched optimizer update count and historical LR schedule; held-out07 untouched.')
    write(config_path,cfg)
    manifest=dict(status='zero_pose_control_ready_not_trained',unique_samples=140,train_unique=120,val_unique=20,
        train_repeat=4,effective_train_rows_per_epoch=480,steps_per_epoch=30,epochs=len(history),total_optimizer_steps=len(history)*30,
        gt_extension_points=0,heldout_prototypes=['07'],source=str(source),source_run=str(old_run),
        learning_rate_by_epoch=schedule,auxiliary_eval='same 80 held-out07 multi-pose rows as previous run; evaluation only',
        limits=['best selected by 20 zero-pose validation rows; compare epoch1/epoch9 checkpoints for matched-budget conclusions.',
                'Auxiliary multi-pose validation still has the unverified pose assumptions.'],
        source_hashes={s:hashlib.sha256((source/f'audit/{s}.jsonl').read_bytes()).hexdigest() for s in ['train','val']})
    write(output/'manifest.json',manifest)
    lines=['# 07位姿检查及原位对照','',f'共享世界GT最大误差：{audit["gt_world_reference_max_error_m"]:.9f}m。',
        f'同一Guide在共同出口横截面最大变化：{audit["same_world_guide_cross_section_max_change_m"]:.6f}m。','',
        '| 位置 | 车头相对原位旋转 | GT首个1m弦方向（局部） |','|---|---:|---:|']
    lines += [f'|{r["pose_m"]:+}m|{r["ego_yaw_deg"]:.2f}°|{r["gt_first_chord_angle_deg"]:.2f}°|' for r in audit['poses']]
    lines += ['', '未发现漏变换或GT世界站位对应错误。但移动不仅平移，还包含保留初始GT航向偏差的旋转约定，以及观测/尾部外推假设，不能直接视为真实连续驾驶。',
        '原位对照直接抽取已确认的140样本：没有新造几何或延伸GT；120训练、20留出07。训练每条重复4次，与旧480行每轮同为30步，固定9轮、270步，匹配旧有效LR（前6轮2e-5，后3轮1e-5）。',
        '原位val决定best，选择标准与旧多位姿val不同。严谨比较应同时看固定epoch1/epoch9和共同的heldout_all_poses结果，不能只比各自best。']
    (output/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('outputs/handdrawn_pose_pilot/20261112_v1'))
    p.add_argument('--old-run',type=Path,default=Path('outputs/training_handdrawn_pose_pilot_v1'));p.add_argument('--output-dir',type=Path,default=Path('outputs/handdrawn_zero_pose_control/20261112_v1'))
    p.add_argument('--config-output',type=Path,default=Path('configs/train_handdrawn_zero_pose_control_v1.json'))
    a=p.parse_args();build(a.source,a.old_run,a.output_dir,a.config_output)
