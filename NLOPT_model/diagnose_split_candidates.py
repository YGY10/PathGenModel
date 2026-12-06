"""Inspect branch coverage of existing recovery without changing the solver."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from NLOPT_model import rebuild_guide_path_nlopt as solver
from NLOPT_model.run_nlopt_scene import scene_guide_stations, scene_lines, save_plot


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'NLOPT_model/outputs/20261130_151858_026478/summary.json'
    saved = json.loads(source.read_text())
    scene = json.loads(Path(saved['input_json']).read_text())
    cfg = solver.NloptConfig(**{k: v for k, v in saved['config'].items() if k != 'curb_repel_distance'})
    guide = np.asarray(scene['reference_line'])
    problem = solver.GuidePathProblem(guide, scene['lane_markings'], scene['road_boundaries'], cfg,
                                     guide_s=scene_guide_stations(scene, guide), guide_segments=scene['guide_segments'])
    output = root / 'NLOPT_model/outputs' / datetime.now().strftime('candidate_diagnosis_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    initial = problem.clearance_diagnostics(np.zeros(len(problem.s)))
    violated = [row for row in initial if row['distance'] < row['required_clearance_m'] + cfg.curb_margin]
    first = max(0, min(row['first'] for row in violated)-4)
    last = min(len(problem.s)-1, max(row['last'] for row in violated)+4)
    points = [[] for _ in problem.s]; links = [[] for _ in problem.s]
    for a, b, line, indices in problem.curb_queries:
        if first <= a <= b <= last:
            (points if a == b else links)[a].append((problem.lines[line]['geometry'][indices],
                                                   problem.lines[line]['clearance'] + cfg.curb_margin))
    # Classify branches geometrically at s=20 by side of line_3, directed +x.
    boundary = np.asarray(next(line for line in scene['lane_markings'] if line['id'] == 'line_3')['points'])
    if boundary[-1, 0] < boundary[0, 0]: boundary = boundary[::-1]
    direction = boundary[-1] - boundary[0]
    curb = np.asarray(next(line for line in scene['road_boundaries'] if line['id'] == 'curb_1')['points'])
    curb_geometry = solver._SegmentGeometry.from_endpoints(curb[:-1], curb[1:])
    tip_distance, _, closest = solver._nearest(boundary[0], curb_geometry)
    pivot = int(np.argmin(abs(problem.s-20))) - first
    def branch(offsets):
        xy = problem.guide[pivot+first] + np.asarray(offsets)[..., None] * problem.normals[pivot+first]
        above_solid = solver._cross(direction, xy-boundary[0]) > 0
        flat = xy.reshape(-1, 2)
        below_curb = np.array([point[1] < solver._nearest(point, curb_geometry)[2][1] for point in flat]).reshape(xy.shape[:-1])
        return above_solid & below_curb
    reports = []
    refined_left = False
    for divisions in (16, 32, 80, 160):
        grid = np.linspace(-cfg.max_lateral_offset, cfg.max_lateral_offset, 2*divisions+1)
        options, connections, checked = solver._joint_layers(
            problem, first, last, grid, points, links, np.zeros(len(problem.s), dtype=bool))
        report = dict(step_m=cfg.max_lateral_offset/divisions, candidate_links_checked=checked,
                      graph_connected=options is not None, branches={})
        if options is not None:
            report['reachable_left_nodes_at_s20'] = int(branch(options[pivot]).sum())
            unrestricted = solver._joint_offsets(options, connections, np.diff(problem.s[first:last+1]), cfg)
            report['unrestricted_branch'] = 'left' if branch(unrestricted[pivot]) else 'right'
            for name, keep in [('left', branch(options[pivot])), ('right', ~branch(options[pivot]))]:
                if not np.any(keep):
                    report['branches'][name] = {'feasible_grid_path': False}; continue
                opts = [v.copy() for v in options]; conns = [v.copy() for v in connections]
                opts[pivot] = opts[pivot][keep]
                if pivot: conns[pivot-1] = conns[pivot-1][:, keep]
                if pivot < len(opts)-1: conns[pivot] = conns[pivot][keep, :]
                route = solver._joint_offsets(opts, conns, np.diff(problem.s[first:last+1]), cfg)
                if route is None:
                    report['branches'][name] = {'feasible_grid_path': False}; continue
                seed = np.zeros(len(problem.s)); seed[first:last+1] = route
                values, _ = problem.constraints(seed, jacobian=False, output_float=True)
                row = dict(feasible_grid_path=bool(values.max() <= cfg.curb_tolerance),
                           max_constraint_value=float(values.max()), offset_s20=float(seed[pivot+first]),
                           seed_cost=problem.objective(seed)[0])
                report['branches'][name] = row
                if name == 'left' and row['feasible_grid_path'] and not refined_left:
                    path, debug = solver._solve(problem, seed, fixed_mask=np.zeros(len(seed), dtype=bool))
                    refined_left = True
                    row.update(refined_accepted=debug['accepted'], error=debug['error'],
                               solver_status=debug['solver_status'], evaluations=debug['evaluations'],
                               final_cost=debug['candidate_cost'], cost_terms=debug['point_costs'].sum(axis=0).tolist(),
                               refined_branch='left' if branch(debug['offsets'][pivot+first]) else 'right')
                    (output/'left_candidate.json').write_text(json.dumps(dict(seed_offsets=seed.tolist(),
                        candidate_offsets=debug['offsets'].tolist(), path_xy=None if path is None else path.tolist(),
                        clearance=debug['curb_clearance'], **row), indent=2))
                    debug['repair'] = {'outcome': 'baseline_accepted'}
                    save_plot(output/'left_candidate.png', 'Left branch diagnostic', guide,
                              scene_lines(scene, 'lane_markings'), scene_lines(scene, 'road_boundaries'), None, path, debug)
        reports.append(report)
        print(json.dumps(report), flush=True)
        if refined_left: break
    final_offsets = np.asarray(saved['lateral_offsets_m'])
    crossings = [row for row in initial if row['distance'] == 0] or [min(violated, key=lambda row: row['distance'])]
    (output/'report.json').write_text(json.dumps(dict(source_summary=str(source),
        solver_sha256=hashlib.sha256(Path(solver.__file__).read_bytes()).hexdigest(),
        branch_definition='left target: above line_3 directed +x AND below curb_1 at Guide s=20; diagnostic only',
        saved_repair=saved['repair'], window=[float(problem.s[first]), float(problem.s[last])],
        alternative_pivot_stations=[float(problem.s[row['last']]) for row in crossings],
        bottleneck=dict(solid_id='line_3',curb_id='curb_1', solid_tip_xy=boundary[0].tolist(),
                        closest_curb_xy=closest.tolist(), gap_m=tip_distance,
                        hard_clearance_sum_m=cfg.half_vehicle_width+cfg.curb_repel_distance,
                        clearance_deficit_m=cfg.half_vehicle_width+cfg.curb_repel_distance-tip_distance),
        saved_final_cost=problem.objective(final_offsets)[0],
        saved_cost_terms=problem.objective(final_offsets)[2].sum(axis=0).tolist(), grids=reports), indent=2))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Circle
    fig=Figure(figsize=(8,7),layout='constrained'); FigureCanvasAgg(fig); ax=fig.subplots()
    ax.plot(-curb[:,1],curb[:,0],color='#343434',label='curb_1')
    ax.plot(-boundary[:,1],boundary[:,0],color='#407fe8',label='line_3 (solid)')
    ax.plot(-guide[:,1],guide[:,0],'--',color='#d58b00',label='Guide')
    final=np.asarray(saved['path_xy']); ax.plot(-final[:,1],final[:,0],color='#bb2f4a',label='Saved right-branch result')
    ax.add_patch(Circle((-boundary[0,1],boundary[0,0]),cfg.half_vehicle_width,color='#407fe8',alpha=.18))
    ax.add_patch(Circle((-closest[1],closest[0]),cfg.curb_repel_distance,color='#343434',alpha=.12))
    ax.plot([-boundary[0,1],-closest[1]],[boundary[0,0],closest[0]],':',color='#853880',lw=2)
    ax.set(xlim=(-7,-.5),ylim=(10,19),aspect='equal',xlabel='Right (-ego y), m',ylabel='Forward (ego x), m',
           title=f'Left entrance: gap {tip_distance:.4f} m < required sum {cfg.half_vehicle_width+cfg.curb_repel_distance:.1f} m')
    ax.legend(loc='best');ax.grid(alpha=.2);fig.savefig(output/'entrance_zoom.png',dpi=160)
    print(output, flush=True)


if __name__ == '__main__':
    main()
