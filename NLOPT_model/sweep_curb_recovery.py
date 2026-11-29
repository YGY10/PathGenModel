"""Run the spacing and single-curb gap sweeps from the existing two-curb case.

Run from the repository root with: python -m NLOPT_model.sweep_curb_recovery
Shapely is used only for independent verification, never as solver input.
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, box
from shapely.ops import substring, unary_union

from . import rebuild_guide_path_nlopt as solver


OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
SPACINGS = (27, 24, 21, 18, 17, 16, 15, 14, 13, 12.5, 12, 11, 10, 8, 6)
GAPS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20)
GAP_CONTROL_SPACING_M = 18  # Keep the same control as the original spacing and gap sweep.
GUIDE = [[0, 0], [80, 0]]
UPPER_TIP_X = 20.5
UPPER = [[-4, 4], [10, 4], [18, -0.25], [23, -0.25], [31, 4], [85, 4]]
CFG = solver.NloptConfig()
STATUS = {
    "recovered": ("Recovered", "#087f5b"),
    "baseline_accepted": ("Baseline accepted", "#1765af"),
    "feasible_miss": ("Feasible path missed", "#c26d00"),
    "blocked": ("Geometrically blocked", "#bc3850"),
    "unresolved": ("Undetermined", "#777777"),
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_scene(sweep, spacing, gap):
    shift = spacing - 27
    intact_lower = LineString([[-4, -4], [37 + shift, -4], [45 + shift, 0.25],
                               [50 + shift, 0.25], [58 + shift, -4], [85, -4]])
    lower = [intact_lower]
    gap_chord = 0.0
    if gap:
        center = intact_lower.project(shapely.Point(UPPER_TIP_X + spacing, 0.25))
        lower = [substring(intact_lower, 0, center - gap / 2),
                 substring(intact_lower, center + gap / 2, intact_lower.length)]
        gap_chord = float(shapely.Point(lower[0].coords[-1]).distance(shapely.Point(lower[1].coords[0])))
    objects = [{"id": "upper_curb", "points": UPPER}]
    for i, line in enumerate(lower, start=1):
        objects.append({"id": f"lower_curb_{i}", "points": list(line.coords)})
    parameter = spacing if sweep == "spacing" else gap
    scene = {"id": f"{sweep}_{parameter:g}m", "reference_line": GUIDE, "lane_markings": [],
             "road_boundaries": objects}
    return scene, intact_lower, gap_chord


def has_blocking_barrier(lines):
    """Test whether a strict subset of the forbidden area spans the offset band."""
    limit = CFG.max_lateral_offset
    band = box(0, -limit, 80, limit)
    radius = CFG.curb_repel_distance - 1e-6
    forbidden = unary_union([line.buffer(radius, quad_segs=32).intersection(band) for line in lines])
    bottom = LineString([(0, -limit), (80, -limit)])
    top = LineString([(0, limit), (80, limit)])
    return any(part.intersects(bottom) and part.intersects(top) for part in shapely.get_parts(forbidden))


def feasible_reference(curbs, grid_step, prefix):
    """Find a feasible witness on the same 2 m stations, checking every whole segment."""
    stations = np.arange(0., 80. + CFG.sample_step, CFG.sample_step)
    limit = CFG.max_lateral_offset
    offsets = np.linspace(-limit, limit, round(2 * limit / grid_step) + 1)
    center = np.argmin(np.abs(offsets))
    nodes = np.stack(np.broadcast_arrays(stations[:, None], offsets[None, :]), axis=-1)
    clearance = CFG.curb_repel_distance + CFG.curb_margin
    available = shapely.distance(shapely.points(nodes), curbs) >= clearance
    available[:max(1, prefix), :center] = False
    available[:max(1, prefix), center + 1:] = False
    if not available[0, center]:
        return None
    previous = np.array([center])
    costs = np.zeros(1)
    parents = np.full(available.shape, -1, dtype=int)
    for i in range(1, len(stations)):
        current = np.flatnonzero(available[i])
        if not len(current):
            return None
        start, end = np.meshgrid(previous, current, indexing="ij")
        xy = np.stack((nodes[i - 1, start], nodes[i, end]), axis=-2)
        safe = shapely.distance(shapely.linestrings(xy), curbs) >= clearance
        weights = costs[:, None] + 4 * (offsets[end] - offsets[start])**2 + offsets[end]**2
        weights[~safe] = np.inf
        best = np.argmin(weights, axis=0)
        costs = weights[best, np.arange(len(current))]
        reachable = np.isfinite(costs)
        if not reachable.any():
            return None
        previous = current[reachable]
        costs = costs[reachable]
        parents[i, previous] = start[best[reachable], np.flatnonzero(reachable)]
    index = int(previous[np.argmin(costs)])
    route = [nodes[-1, index]]
    for i in range(len(stations) - 1, 0, -1):
        index = parents[i, index]
        route.append(nodes[i - 1, index])
    path = np.asarray(route[::-1])
    assert LineString(path).distance(curbs) >= clearance
    return path


def run_scene(destination, sweep, spacing, gap):
    scene, intact_lower, gap_chord = make_scene(sweep, spacing, gap)
    stored_input = destination / "inputs" / f"{scene['id']}.json"
    write_json(stored_input, scene)
    path, debug = solver.rebuild_guide_path_by_nlopt(GUIDE, curbs=scene["road_boundaries"], config=CFG)
    repair = debug["repair"]
    lines = [LineString(np.asarray(curb["points"], dtype=np.float32).astype(float))
             for curb in scene["road_boundaries"]]
    curbs = MultiLineString(lines)
    blocked = has_blocking_barrier(lines)
    prefix = repair.get("fixed_prefix_points", 0)
    reference, grid_step = None, None
    if path is not None:
        status = repair["outcome"]
        assert status in ("recovered", "baseline_accepted")
        assert not blocked and LineString(path).distance(curbs) >= CFG.curb_repel_distance
        assert np.max(np.abs(path[:, 1])) <= CFG.max_lateral_offset
    elif blocked:
        status = "blocked"
    else:
        for grid_step in (0.05, 0.025):
            reference = feasible_reference(curbs, grid_step, prefix)
            if reference is not None:
                break
        status = "feasible_miss" if reference is not None else "unresolved"

    lower_tip = UPPER_TIP_X + spacing
    stats = dict(sweep=sweep, spacing_m=spacing, gap_along_curb_m=gap, gap_chord_m=gap_chord,
                 input=str(stored_input.relative_to(destination)), status=status,
                 repair_outcome=repair["outcome"], original_error=repair["baseline"]["error"],
                 seed_source=repair.get("seed_source"), joint=repair.get("joint"),
                 candidates_checked=repair["candidates_checked"], search_ms=repair.get("search_ms", 0),
                 total_ms=debug["total_ms"], fixed_prefix_points=prefix, witness_grid_step_m=grid_step,
                 witness_clearance_m=LineString(reference).distance(curbs) if reference is not None else None,
                 clearance_m=LineString(path).distance(curbs) if path is not None else None,
                 intact_lower_clearance_m=LineString(path).distance(intact_lower) if path is not None else None,
                 lower_tip_offset_m=float(np.interp(lower_tip, path[:, 0], path[:, 1])) if path is not None else None,
                 path_xy=path.tolist() if path is not None else None,
                 baseline_candidate_xy=debug["candidate_xy"].tolist() if path is None else None,
                 witness_xy=reference.tolist() if reference is not None else None)
    print(f"{scene['id']:>13}  {status:18}  {stats['candidates_checked']:3} candidates  {stats['total_ms']/1000:.2f}s",
          flush=True)
    return stats


def plot_metrics(destination, spacing_rows, gap_rows):
    figure = Figure(figsize=(12, 9), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2, sharex="col")
    statuses = list(STATUS)
    for column, rows, parameter, label in (
            (0, spacing_rows, "spacing_m", "Protrusion center spacing (m)"),
            (1, gap_rows, "gap_along_curb_m", "Gap length along lower curb (m)")):
        order = sorted(rows, key=lambda row: row[parameter])
        x = [row[parameter] for row in order]
        for status, (_, color) in STATUS.items():
            hits = [row[parameter] for row in order if row["status"] == status]
            axes[0, column].scatter(hits, [statuses.index(status)] * len(hits), color=color, s=36, zorder=2)
        axes[0, column].set_yticks(range(len(statuses)), [item[0] for item in STATUS.values()])
        axes[0, column].set_ylim(len(statuses) - 0.6, -0.4)
        middle = axes[1, column]
        offset = [np.nan if row["lower_tip_offset_m"] is None else row["lower_tip_offset_m"] for row in order]
        middle.plot(x, offset, "o-", color="#1765af", label="Offset at lower protrusion")
        if column == 1:
            intact = [np.nan if row["intact_lower_clearance_m"] is None else row["intact_lower_clearance_m"]
                      for row in order]
            middle.plot(x, intact, "s--", color="#bc3850", label="Distance to intact lower curb")
            middle.axhline(CFG.curb_repel_distance, color="#bc3850", linewidth=0.8, alpha=0.55)
        middle.axhline(0, color="#8b8b8b", linewidth=0.8)
        middle.set_ylabel("Metres")
        middle.legend(loc="best", fontsize=8)
        bottom = axes[2, column]
        count = bottom.twinx()
        a, = bottom.plot(x, [row["total_ms"] / 1000 for row in order], "o-", color="#6252a7", label="Total time")
        b, = count.plot(x, [row["candidates_checked"] for row in order], "s--", color="#728235", label="Local candidates")
        bottom.set(xlabel=label, ylabel="Time (s)")
        count.set_ylabel("Local candidates")
        bottom.legend(handles=[a, b], loc="best", fontsize=8)
        if column == 0:
            bottom.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            bottom.invert_xaxis()
        else:
            bottom.set_xticks(x, [f"{value:g}" for value in x])
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
    figure.suptitle("Curb-crossing recovery under spacing and single-curb gaps")
    canvas.print_figure(destination, dpi=155)


def plot_selected(destination, rows):
    figure = Figure(figsize=(11, 2.35 * len(rows)), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(len(rows), 1, sharex=True))
    for row, ax in zip(rows, axes):
        scene = json.loads((destination.parent / row["input"]).read_text())
        if row["gap_along_curb_m"]:
            _, intact, _ = make_scene("gap", row["spacing_m"], 0)
            ax.plot(*np.asarray(intact.coords).T, ":", color="#bc3850", label="Intact curb reference")
        for i, curb in enumerate(scene["road_boundaries"]):
            points = np.asarray(curb["points"])
            ax.plot(*points.T, color="#333333", linewidth=1.4, label="Observed curbs" if i == 0 else None)
        ax.plot(*np.asarray(GUIDE).T, "--", color="#d58b00", label="Guide")
        for field, label, style, color in (
                ("path_xy", "Accepted path", "-", "#1765af"),
                ("witness_xy", "Verified feasible path", "-", "#087f5b"),
                ("baseline_candidate_xy", "Rejected candidate", ":", "#bc3850")):
            if row[field] is not None:
                ax.plot(*np.asarray(row[field]).T, linestyle=style, color=color, label=label)
        ax.set(title=f"Spacing {row['spacing_m']:g} m / gap {row['gap_along_curb_m']:g} m  |  {STATUS[row['status']][0]}",
               ylabel="Left y (m)", xlim=(0, 80), ylim=(-4.6, 4.6))
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", ncols=2, fontsize=8)
    axes[-1].set_xlabel("Forward x (m)")
    canvas.print_figure(destination, dpi=155)


def verify_witness_refinement(destination, spacing_rows):
    misses = [row for row in spacing_rows if row["witness_xy"] is not None]
    if not misses:
        return []
    reports = []
    for row in (misses[0], misses[-1]) if len(misses) > 1 else misses:
        scene = json.loads((destination / row["input"]).read_text())
        problem = solver.GuidePathProblem(GUIDE, [], scene["road_boundaries"], CFG)
        witness = np.asarray(row["witness_xy"])
        np.testing.assert_array_equal(witness[:, 0], problem.s)
        path, debug = solver._solve(problem, witness[:, 1].copy(), row["fixed_prefix_points"])
        curbs = MultiLineString([obj["points"] for obj in scene["road_boundaries"]])
        clearance = None if path is None else LineString(path).distance(curbs)
        assert clearance is None or clearance >= CFG.curb_repel_distance
        reports.append(dict(spacing_m=row["spacing_m"], accepted=path is not None,
                            input_clearance_m=row["witness_clearance_m"], refined_clearance_m=clearance,
                            evaluations=debug["evaluations"], solve_ms=debug["solve_ms"], error=debug["error"]))
    return reports


def main():
    destination = OUTPUT_ROOT / datetime.now().strftime("curb_sweep_%Y%m%d_%H%M%S_%f")
    (destination / "inputs").mkdir(parents=True, exist_ok=False)
    print(destination, flush=True)
    spacing_rows = [run_scene(destination, "spacing", spacing, 0) for spacing in SPACINGS]
    fixed_spacing = GAP_CONTROL_SPACING_M
    gap_control = next(row for row in spacing_rows if row["spacing_m"] == fixed_spacing)
    gap_rows = [run_scene(destination, "gap", fixed_spacing, gap) for gap in GAPS]
    gap_start = gap_rows[0]
    np.testing.assert_array_equal(gap_start["path_xy"], gap_control["path_xy"])
    selected = [gap_control]
    joint_cases = [row for row in spacing_rows if row["seed_source"] == "joint"]
    if joint_cases:
        selected.append(min(joint_cases, key=lambda row: row["spacing_m"]))
    for status in ("feasible_miss", "blocked"):
        row = next((row for row in spacing_rows if row["status"] == status), None)
        if row is not None:
            selected.append(row)
    selected.append(gap_rows[-1])
    write_json(destination / "results.json", dict(
        solver_sha256=hashlib.sha256(Path(solver.__file__).read_bytes()).hexdigest(),
        config=vars(CFG), gap_control_spacing_m=fixed_spacing, spacing=spacing_rows, gaps=gap_rows,
        witness_refinement=verify_witness_refinement(destination, spacing_rows)))
    plot_metrics(destination / "sweeps.png", spacing_rows, gap_rows)
    plot_selected(destination / "selected_paths.png", selected)
    print(f"Complete: {destination}", flush=True)


if __name__ == "__main__":
    main()
