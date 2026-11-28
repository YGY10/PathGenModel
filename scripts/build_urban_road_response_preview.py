"""27 review-only, paired road/Guide interventions on approved hand drawings.

This preserves supplied spans and topology instead of creating a new junction.
Deformed observations are hypotheses, not recovered physical road truth.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infer import encode_input, prepare_sample
from scene_editor import curve_points, sample_guide
from scripts.build_handdrawn_multiguide import deform
from scripts.build_prototype_families import SPECS, at, stations, write

FIELDS = ('lane_markings', 'road_boundaries', 'stop_lines', 'crosswalks')
CASES = ((1, '01_left'), (6, '02_right'), (3, '03_addition'))
ROAD_SHIFTS = (-1.0, 0.0, 1.0)
GUIDE_SHIFTS = (-0.3, 0.0, 0.3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(gt):
    anchor = at(gt, [0, 8, 55, 70])
    axis = anchor[2] - anchor[0]
    axis /= np.linalg.norm(axis)
    direction = at(gt, [69, 71])
    tangent = direction[1] - direction[0]
    tangent /= np.linalg.norm(tangent)
    return dict(axis=axis, exit_normal=np.array([-tangent[1], tangent[0]]),
                start=float(anchor[1] @ axis), end=float(anchor[2] @ axis))


def profile(points, spec):
    u = np.clip((np.asarray(points) @ spec['axis'] - spec['start']) /
                (spec['end'] - spec['start']), 0., 1.)
    return u**3 * (10 - 15*u + 6*u*u)


def warp(points, amount, spec):
    p = np.asarray(points, dtype=float)
    return p + amount * profile(p, spec)[..., None] * spec['exit_normal']


def jacobian(point, amount, spec):
    u = np.clip((np.asarray(point) @ spec['axis'] - spec['start']) /
                (spec['end'] - spec['start']), 0., 1.)
    slope = 30*u*u*(1-u)**2 / (spec['end'] - spec['start'])
    return np.eye(2) + amount*slope*np.outer(spec['exit_normal'], spec['axis'])


def transform_box(points, amount, spec):
    """Move center and rotate rigidly with local road rotation; never shear boxes."""
    p = np.asarray(points, float)
    center = p.mean(0)
    u, _, vt = np.linalg.svd(jacobian(center, amount, spec))
    rotation = u @ vt
    assert np.linalg.det(rotation) > 0
    return (p-center) @ rotation.T + warp(center, amount, spec)


def road_variant(raw, dense_gt, amount, spec):
    row = copy.deepcopy(raw)
    if amount == 0:
        return row
    for field in FIELDS:
        for obj in row[field]:
            p = np.asarray(obj['points'], float)
            obj['points'] = (transform_box(p, amount, spec) if field in
                             ('stop_lines', 'crosswalks') else warp(p, amount, spec)).tolist()
    dense = warp(dense_gt, amount, spec)
    if stations(dense)[-1] < 80:
        raise ValueError('Changed GT has insufficient coverage; no extension allowed')
    row['gt_path'] = sample_guide(dense, label='GT')
    return row


def validate(row, raw, dense_gt, amount, spec):
    import torch
    encoded = encode_input(prepare_sample(row), 32, 32)
    count = sum(len(row[f]) for f in FIELDS)
    if int(encoded['polyline_mask'].sum()) != count:
        raise ValueError('Input was truncated')
    for v in encoded.values():
        if not torch.isfinite(v).all():
            raise ValueError('Nonfinite encoded feature')
    other = copy.deepcopy(row)
    other['gt_path'] = np.zeros((81, 2)).tolist()
    tagged = encode_input(prepare_sample(other), 32, 32)
    for key in encoded:
        torch.testing.assert_close(encoded[key], tagged[key], rtol=0, atol=0)
    for field in FIELDS:
        assert len(row[field]) == len(raw[field])
        for old, new in zip(raw[field], row[field]):
            assert {k:v for k,v in old.items() if k != 'points'} == {
                k:v for k,v in new.items() if k != 'points'}
            assert len(old['points']) == len(new['points'])
            if field in ('stop_lines', 'crosswalks'):
                a = np.asarray(old['points']); b = np.asarray(new['points'])
                np.testing.assert_allclose(np.linalg.norm(a[:,None]-a[None,:], axis=-1),
                                           np.linalg.norm(b[:,None]-b[None,:], axis=-1), atol=1e-8)
    assert row['navigation'] == raw['navigation']
    for key in ('gt_path', 'reference_line'):
        p = np.asarray(row[key]); steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
        if p.shape != (81, 2) or steps.min() < .97 or steps.max() > 1.001:
            raise ValueError('Invalid arclength sampling: '+key)
    np.testing.assert_array_equal(row['gt_path'][0], [0., 0.])
    probe = at(dense_gt, np.linspace(0, stations(dense_gt)[-1], 501))
    singular = np.array([np.linalg.svd(jacobian(p, amount, spec), compute_uv=False) for p in probe])
    if singular.min() < .9 or singular.max() > 1.1:
        raise ValueError('Road deformation locally changes metric by more than 10%')
    # This is a local deformation bound, NOT a measured lane-width guarantee.
    return dict(retained_objects=count, gt_metadata_excluded_from_features=True,
                local_metric_scale_min=float(singular.min()),
                local_metric_scale_max=float(singular.max()),
                source_gt_length_m=float(stations(dense_gt)[-1]),
                deformed_gt_length_m=float(stations(warp(dense_gt, amount, spec))[-1]))


def draw(ax, row, original, title, limits=None, zoom=None):
    colors = dict(lane_markings='#357ce0', road_boundaries='#424c5b',
                  stop_lines='#dd5555', crosswalks='#9873c4')
    for field in FIELDS:
        for obj in row[field]:
            p = np.asarray(obj['points'])
            if field in ('stop_lines', 'crosswalks'):
                p = np.r_[p, p[:1]]
            ax.plot(-p[:,1], p[:,0], color=colors[field], linewidth=1.25,
                    linestyle='--' if obj.get('line_style') == 'dashed' else '-')
    before = np.asarray(original['gt_path'])
    ax.plot(-before[:,1], before[:,0], ':', color='#aaaaaa', lw=1, label='原始 GT')
    gt = np.asarray(row['gt_path']); guide = np.asarray(row['reference_line'])
    ax.plot(-gt[:,1], gt[:,0], color='#13985a', lw=1.7, label='候选 GT（非预测）')
    ax.plot(-guide[:,1], guide[:,0], '--', color='#e19a13', lw=1.4, label='Guide')
    ax.scatter(0, 0, marker='^', c='#202c3c', s=35, zorder=8)
    ax.set_aspect('equal'); ax.grid(alpha=.18); ax.set_title(title, fontsize=11)
    ax.set_xlabel('右向 −y / m'); ax.set_ylabel('前向 x / m')
    if zoom is not None:
        ax.set_xlim(-zoom[1]-8, -zoom[1]+8); ax.set_ylim(zoom[0]-8, zoom[0]+8)
    elif limits is not None:
        ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1])


def render(folder, title, raw, variants, dense_gt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    pts = [np.asarray(o['points']) for field in FIELDS for r in variants.values() for o in r[field]]
    pts += [np.asarray(r[k]) for r in variants.values() for k in ('gt_path', 'reference_line')]
    p = np.concatenate(pts)
    limits = ((-p[:,1].max()-3, -p[:,1].min()+3), (min(-4, p[:,0].min()-2), p[:,0].max()+3))
    zoom = at(dense_gt, [62])[0]
    fig, axes = plt.subplots(3, 3, figsize=(17, 21), layout='constrained')
    for ri, road in enumerate(ROAD_SHIFTS):
        for gi, guide in enumerate(GUIDE_SHIFTS):
            draw(axes[ri, gi], variants[ri, gi], raw,
                 f'R{ri+1}G{gi+1} 道路 {road:+.1f}m / Guide {guide:+.1f}m', limits)
    fig.suptitle(title+'｜行：道路变化，列：Guide变化；绿色不是模型输出', fontsize=16)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncol=3)
    fig.savefig(folder/'contact_sheet.png', dpi=115); plt.close(fig)
    for filename, selected, caption in (
        ('road_comparison.png', [(i,1) for i in range(3)], 'Guide 完全固定，观察道路和 GT 的变化'),
        ('guide_comparison.png', [(1,j) for j in range(3)], '道路及 GT 完全固定，观察 Guide 的变化')):
        fig, axes = plt.subplots(2, 3, figsize=(17, 13), layout='constrained',
                                 gridspec_kw={'height_ratios':[2,1]})
        for col, (ri, gi) in enumerate(selected):
            label = f'R{ri+1}G{gi+1} 道路{ROAD_SHIFTS[ri]:+.1f}m / Guide{GUIDE_SHIFTS[gi]:+.1f}m'
            draw(axes[0,col], variants[ri,gi], raw, label, limits)
            draw(axes[1,col], variants[ri,gi], raw, '出口放大（相同世界范围）', zoom=zoom)
        fig.suptitle(title+'｜'+caption, fontsize=15)
        fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncol=3)
        fig.savefig(folder/filename, dpi=115); plt.close(fig)
    for (ri,gi), row in variants.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout='constrained')
        draw(axes[0], row, raw, title+f' R{ri+1}G{gi+1}', limits)
        draw(axes[1], row, raw, '出口局部：绿 GT / 橙 Guide / 灰点线原始 GT', zoom=zoom)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3)
        fig.savefig(folder/f'R{ri+1}G{gi+1}'/'preview.png', dpi=115); plt.close(fig)


def build(source, output):
    import torch
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(output/'.mpl_cache'))
    cards = []; manifest = []; allrows = []
    for index, name in CASES:
        suffix, title = SPECS[index]
        matches = [p.parent for p in source.glob('*/input.json') if p.parent.name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous source '+suffix)
        origin = matches[0]; hashes = {f:digest(origin/f) for f in ('input.json','scene.json')}
        raw = json.loads((origin/'input.json').read_text()); scene = json.loads((origin/'scene.json').read_text())
        dense = {e['kind']:np.asarray(curve_points(e)) for e in scene['entities'] if e['kind'] in ('gt','guide')}
        np.testing.assert_allclose(sample_guide(dense['gt']), raw['gt_path'], atol=1e-6)
        spec = frame(dense['gt']); folder = output/name; folder.mkdir()
        write(folder/'original_input.json', raw)
        guides = [deform(dense['guide'], 'plateau', a)[0].tolist() if a else raw['reference_line'] for a in GUIDE_SHIFTS]
        variants = {}; reports = []; encoded_rows = {}
        for ri, amount in enumerate(ROAD_SHIFTS):
            road = road_variant(raw, dense['gt'], amount, spec)
            for gi, guide in enumerate(guides):
                row = copy.deepcopy(road); row['reference_line'] = copy.deepcopy(guide)
                row['id'] = f'urban_review_{name}_R{ri+1}G{gi+1}'
                report = validate(row, raw, dense['gt'], amount, spec)
                variants[ri,gi] = row
                encoded_rows[ri,gi] = encode_input(prepare_sample(row), 32, 32)
                sub = folder/f'R{ri+1}G{gi+1}'; sub.mkdir()
                write(sub/'input.json', row)
                write(sub/'reference.json', dict(gt_path=row['gt_path'], status='user_reference_or_jointly_deformed_review_hypothesis'))
                np.savez_compressed(sub/'model_input.npz', **{k:v.cpu().numpy() for k,v in encoded_rows[ri,gi].items()})
                allrows.append(row); reports.append(dict(case=sub.name, road_shift_m=amount, guide_shift_m=GUIDE_SHIFTS[gi], validation=report))
        for ri in range(3):
            for gi in range(3):
                for field in FIELDS+('gt_path','navigation'):
                    assert variants[ri,gi][field] == variants[ri,1][field]
                for key in encoded_rows[ri,gi]:
                    if key != 'guide':
                        torch.testing.assert_close(encoded_rows[ri,gi][key], encoded_rows[ri,1][key], rtol=0, atol=0)
        for gi in range(3):
            for ri in range(3):
                assert variants[ri,gi]['reference_line'] == variants[1,gi]['reference_line']
                torch.testing.assert_close(encoded_rows[ri,gi]['guide'], encoded_rows[1,gi]['guide'], rtol=0, atol=0)
        for field in FIELDS+('gt_path','reference_line','navigation'):
            assert variants[1,1][field] == raw[field]
        render(folder, title, raw, variants, dense['gt'])
        assert all(digest(origin/f) == h for f,h in hashes.items())
        info = dict(folder=name, title=title, source=str(origin), source_sha256=hashes,
                    source_prototype=f'{index+1:02d}', variants=reports,
                    warp={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in spec.items()},
                    status='review_only_coherent_observation_deformation_not_physical_truth',
                    limitations=['Source spans, gaps, IDs and semantics retained; no unseen roads invented.',
                                 'Global smooth deformation bounds local metric change to 10%, not exact lane width preservation.',
                                 'Boxes undergo local rigid motion; not exact pointwise deformation of every vertex.',
                                 'Fixed Guide target identity and GT acceptability require manual review.',
                                 'No physical drivable polygon or collision/safety guarantee; no sensor simulation.',
                                 'No train/val split, model inference or training.'])
        write(folder/'annotation.json', info); manifest.append(info)
        links = ' '.join(f'<a class="case" href="{name}/R{i+1}G{j+1}/preview.png">R{i+1}G{j+1}</a>' for i in range(3) for j in range(3))
        cards.append(f'<section><h2>{html.escape(title)}</h2><p>来源原型 {index+1:02d}。先看固定 Guide 的三道路版本，再看九宫格。</p>'
                     f'<a href="{name}/road_comparison.png"><img src="{name}/road_comparison.png"></a>'
                     f'<p><a href="{name}/contact_sheet.png">九宫格大图</a> · <a href="{name}/guide_comparison.png">固定道路改变 Guide</a> · <a href="{name}/annotation.json">参数与校验</a></p>'
                     f'<details><summary>展开九宫格</summary><img loading="lazy" src="{name}/contact_sheet.png"></details>'
                     f'<p>单例全景＋放大图：{links}</p><p>例如 <a href="{name}/R2G2/input.json">R2G2 原始场景 JSON</a>；各单例目录均有 input.json / model_input.npz / reference.json。</p></section>')
        print(title, ': 9 cases validated', flush=True)
    write(output/'manifest.json', dict(status='review_only_not_training_approved', candidate_count=len(allrows),
          road_shifts_m=list(ROAD_SHIFTS), guide_shifts_m=list(GUIDE_SHIFTS), cases=manifest,
          training_started=False, inference_started=False, ego_pose_changed=False, new_perception_noise=False))
    (output/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in allrows))
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>27例城市道路响应审核</title>
<style>body{font:16px/1.7 system-ui,sans-serif;max-width:1500px;margin:28px auto;padding:0 18px;background:#f3f6fa;color:#24324a}section{background:white;border-radius:12px;padding:22px;margin:26px 0}img{display:block;width:100%;height:auto}a{color:#2059bc}.case{display:inline-block;padding:5px 11px;border:1px solid #ccd7e7;border-radius:5px;margin:4px}.note{padding:15px;background:#fff4d8;border-radius:8px}summary{cursor:pointer}</style>
<h1>城市道路变化 × Guide变化：27例待审核预览</h1>
<p>左转 / 右转 / 增道，各3种道路 × 3种Guide。<b>绿色是候选GT，不是模型预测。当前没有训练或推理。</b></p>
<p class="note">沿用你认可的原型形状和可见片段，施加协调的小幅几何变化；不是从感知恢复出的物理真值，也没有生成新道路或补齐缺失区域。中间版本R2G2保留原始数据。</p>
<p>R1/R2/R3：沿原GT出口左法向 −1 / 0 / +1m，前8m附近不动，逐渐过渡至出口位移。Guide相同列跨道路完全相同。<br>G1/G2/G3：沿原Guide局部左法向 −0.3 / 0 / +0.3m，原始60m之后的源Guide形状不动。道路和GT在同一行完全相同。</p>
<p><b>请审核：</b>①道路连接与车道间隔是否合理；②GT是否仍符合行驶意图；③Guide是否仍表达同一目标。如果有多个出口都合理，请明确告诉我，不强行按单一GT判错。<br>反馈可以写：“左转R1整行不合理 / 右转R3G1的Guide像选了别的车道 / 增道全部可以”。</p>'''
    (output/'gallery.html').write_text(page+''.join(cards)+'</html>')
    print('Review entry:', output/'gallery.html', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'outputs/scene_editor')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output_dir)
