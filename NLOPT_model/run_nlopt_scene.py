"""Plot an NLopt result for the scene JSON selected in INPUT_JSON.

Run from the repository root: python NLOPT_model/run_nlopt_scene.py
For toybev (Python 3.10, NumPy 1.26.4): python -m pip install --no-deps nlopt==2.7.1
"""

from datetime import datetime
import json
from math import isfinite
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__:
    from .rebuild_guide_path_nlopt import rebuild_guide_path_by_nlopt
else:
    from rebuild_guide_path_nlopt import rebuild_guide_path_by_nlopt


ROOT = Path(__file__).resolve().parents[1]
# Set this to the editor's exported input.json or a standalone input JSON.
INPUT_JSON = Path("/home/ygy/PathGenModel/scene_editor/20261129_123222_961492/input.json")
OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
REPAIR_CROSSINGS = True  # Set False to run the original zero-start solver only.


def xy_points(value, name):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain at least two finite [x, y] points")
    return points


def scene_lines(scene, field):
    objects = scene.get(field, [])
    if not isinstance(objects, list):
        raise ValueError(f"{field} must be a list of polylines")
    lines = []
    for index, obj in enumerate(objects):
        name = f"{field}[{index}]"
        if not isinstance(obj, dict):
            raise ValueError(f"{name} must be an object with a points field")
        line_id = obj.get("id", f"{obj.get('source_id', field)}#{index + 1}")
        lines.append({**obj, "id": line_id, "points": xy_points(obj.get("points"), name)})
    return lines


def save_plot(destination, scene_id, guide, bev_lines, curbs, gt, path, debug):
    figure = Figure(figsize=(10, 8), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    ax, offsets_ax = figure.subplots(1, 2)

    def draw(points, label, **style):
        ax.plot(-points[:, 1], points[:, 0], label=label, **style)

    for lines, label, color in ((bev_lines, "Lane markings", "#a0a0a0"), (curbs, "Road boundaries", "#343434")):
        for index, line in enumerate(lines):
            draw(line["points"], label if index == 0 else None, color=color, linewidth=1.3)

    draw(guide, "Guide", color="#d58b00", linestyle="--", linewidth=1.6)
    # if gt is not None:
    #     draw(gt, "GT", color="#18834a", linewidth=1.6)
    draw(debug["sampled_guide"], "Guide samples", color="#d58b00", marker=".", linestyle="none", markersize=4)
    repaired = debug["repair"]["outcome"] == "recovered"
    if repaired:
        label = "Joint recovery seed" if debug["repair"].get("seed_source") == "joint" else "Recovery seed"
        draw(np.asarray(debug["repair"]["seed_xy"]), label, color="#8b63ac", linestyle=":", linewidth=1.4)
    accepted = path is not None
    result_style = {"color": "#1765af", "linestyle": "-"} if accepted else {"color": "#bb2f4a", "linestyle": "--"}
    if accepted:
        draw(path, "NLopt path", linewidth=2.1, **result_style)
    elif len(debug["candidate_xy"]):
        draw(debug["candidate_xy"], "Rejected NLopt candidate", linewidth=2.1, **result_style)
    ax.scatter(0, 0, color="black", marker="^", label="Ego", zorder=5)

    outcome = "Accepted" if accepted else "Rejected"
    if repaired:
        outcome += " after crossing repair"
    figure.suptitle(f"{scene_id}\n{outcome} | solver status {debug['solver_status']} | {debug['evaluations']} evaluations")
    ax.set(xlabel="Right (-ego y), m", ylabel="Forward (ego x), m", aspect="equal")
    if np.ptp(ax.get_xlim()) < 0.2 * np.ptp(ax.get_ylim()):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=2))
    ax.grid(alpha=0.2)
    offsets_ax.axhline(0, color="#a0a0a0", linewidth=1)
    offsets_ax.plot(debug["guide_s"], debug["offsets"], linewidth=1.8, **result_style)
    offsets_ax.set(xlabel="Guide station, m", ylabel="Lateral offset (positive left), m",
                   title="Lateral correction" if accepted else "Rejected candidate offsets")
    offsets_ax.grid(alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    canvas.print_figure(destination, dpi=160)


def main():
    source = ROOT / INPUT_JSON
    scene = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(scene, dict) or "entities" in scene:
        raise ValueError("Use an exported input.json containing reference_line or guide")
    scene_id = scene.get("id", source.stem)
    guide = xy_points(scene.get("reference_line", scene.get("guide")), "Guide")
    bev_lines = scene_lines(scene, "lane_markings")
    curbs = scene_lines(scene, "road_boundaries")
    gt = xy_points(scene["gt_path"], "GT") if scene.get("gt_path") is not None else None

    try:
        path, debug = rebuild_guide_path_by_nlopt(
            guide, bev_lines, curbs, guide_s=scene.get("guide_s"), guide_yaw=scene.get("guide_yaw"),
            repair_crossings=REPAIR_CROSSINGS)
    except ModuleNotFoundError as error:
        if error.name != "nlopt":
            raise
        raise SystemExit("NLopt is missing. In toybev, run: python -m pip install --no-deps nlopt==2.7.1") from None

    summary = {
        "scene_id": scene_id,
        "input_json": str(source),
        "guide_points": len(guide),
        "lane_markings": len(bev_lines),
        "road_boundaries": len(curbs),
        "nlopt_version": debug["nlopt_version"],
        "config": debug["config"],
        "accepted": debug["accepted"],
        "status": debug["status"],
        "solver_status": debug["solver_status"],
        "error": debug["error"],
        "evaluations": debug["evaluations"],
        "solve_ms": debug["solve_ms"],
        "total_ms": debug["total_ms"],
        "repair": debug["repair"],
        "curb_constraints": debug["curb_constraints"],
        "initial_min_queried_curb_clearance_m": min(
            (row["distance"] for row in debug["initial_curb_clearance"]), default=None),
        "candidate_min_queried_curb_clearance_m": min(
            (row["distance"] for row in debug["curb_clearance"]), default=None),
        "initial_cost": debug["initial_cost"],
        "candidate_cost": debug["candidate_cost"] if isfinite(debug["candidate_cost"]) else None,
        "guide_s_m": debug["guide_s"].tolist(),
        "lateral_offsets_m": debug["offsets"].tolist(),
        "path_xy": path.tolist() if path is not None else None,
        "rejected_candidate_xy": debug["candidate_xy"].tolist() if path is None else None,
    }
    destination = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plot(destination / "path.png", scene_id, guide, bev_lines, curbs, gt, path, debug)
    print(f"{scene_id}: {'accepted' if path is not None else 'rejected'} (solver status {debug['solver_status']})")
    if debug["repair"]["attempted"]:
        print(f"Crossing repair: {debug['repair']['outcome']}")
    if debug["error"]:
        print(debug["error"])
    print(f"Results: {destination}")
    return 0 if path is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
