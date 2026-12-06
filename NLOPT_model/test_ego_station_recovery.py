import numpy as np
import pytest

from NLOPT_model import rebuild_guide_path_nlopt as solver


pytest.importorskip("nlopt")


def straight_case(start, curb_x, *, repair=True):
    curb = np.array([[curb_x, -0.04], [curb_x, 0.04]])
    path, debug = solver.rebuild_guide_path_by_nlopt(
        [[start, 0], [40, 0]], curbs=[curb], guide_s=[start, 40], guide_yaw=[0, 0],
        repair_crossings=repair)
    return path, debug, curb


def check_recovered_path(path, debug, curb):
    assert path is not None and debug["repair"]["outcome"] == "recovered"
    assert debug["accepted"] and debug["repair"]["fixed_station_indices"] == []
    distances = [solver.segment_to_traffic_line_distance(start, end, curb[None])[0]
                 for start, end in zip(path.astype(float), path[1:].astype(float))]
    assert min(distances) >= debug["config"]["curb_repel_distance"]


@pytest.mark.parametrize("curb_x", [12, -6])
def test_crossing_recovery_keeps_sampling_grid_and_continuous_clearance(curb_x):
    _, original, _ = straight_case(-10, curb_x, repair=False)
    path, debug, curb = straight_case(-10, curb_x)
    check_recovered_path(path, debug, curb)
    assert debug["repair"]["trigger"] == "initial_crossing"
    np.testing.assert_array_equal(debug["guide_s"], original["guide_s"])
    near_curb = np.argmin(np.abs(debug["guide_s"] - curb_x))
    assert abs(debug["offsets"][near_curb]) >= debug["config"]["curb_repel_distance"]


def test_gap_in_sampling_across_ego_keeps_original_stations():
    _, original, _ = straight_case(-9.9, -1.8, repair=False)
    assert not original["accepted"] and 0 not in original["guide_s"]
    assert any(row["distance"] == 0 and row["first_s"] < 0 < row["last_s"]
               for row in original["initial_curb_clearance"])

    path, debug, curb = straight_case(-9.9, -1.8)
    check_recovered_path(path, debug, curb)
    np.testing.assert_array_equal(debug["guide_s"], original["guide_s"])
    assert all(row["first_s"] == debug["guide_s"][row["first"]] and
               row["last_s"] == debug["guide_s"][row["last"]]
               for row in debug["initial_curb_clearance"])


def test_recovery_checks_guide_but_does_not_require_safe_ego_origin():
    path, debug, curb = straight_case(-9.9, -0.3)
    assert abs(curb[0, 0]) < debug["config"]["curb_repel_distance"]
    check_recovered_path(path, debug, curb)


def test_joint_search_runs_when_all_local_refinements_fail(monkeypatch):
    original_solve = solver._solve
    original_joint_search = solver._joint_repair_candidates
    joint_started = False

    def begin_joint(*args):
        nonlocal joint_started
        joint_started = True
        return original_joint_search(*args)

    def fail_local_refinement(problem, offsets, *args, fixed_mask=None):
        if fixed_mask is not None and not joint_started:
            clearance = problem.clearance_diagnostics(offsets)
            assert min(row["distance"] for row in clearance) >= problem.config.curb_repel_distance
            return None, dict(accepted=False, solver_status=-1, evaluations=0, solve_ms=0.0,
                              initial_curb_clearance=clearance, error="injected local refinement rejection")
        return original_solve(problem, offsets, *args, fixed_mask=fixed_mask)

    monkeypatch.setattr(solver, "_joint_repair_candidates", begin_joint)
    monkeypatch.setattr(solver, "_solve", fail_local_refinement)
    path, debug = solver.rebuild_guide_path_by_nlopt(
        [[0, 0], [40, 0]], curbs=[[[12, -0.04], [12, 0.04]], [[18, -0.04], [18, 0.04]]])
    assert path is not None and joint_started
    assert debug["repair"]["seed_source"] == "joint"
    attempts = debug["repair"]["attempts"]
    assert any(attempt["seed_source"] == "local" and not attempt["accepted"] for attempt in attempts)
    assert attempts[debug["repair"]["selected_attempt"]]["accepted"]
