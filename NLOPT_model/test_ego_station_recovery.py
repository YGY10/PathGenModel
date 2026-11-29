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
    repair = debug["repair"]
    anchor = repair["ego_anchor_index"]
    assert debug["guide_s"][anchor] == 0 and debug["offsets"][anchor] == 0
    np.testing.assert_array_equal(path[repair["fixed_station_indices"]],
                                  debug["sampled_guide"][repair["fixed_station_indices"]])
    distances = [solver.segment_to_traffic_line_distance(start, end, curb[None])[0]
                 for start, end in zip(path.astype(float), path[1:].astype(float))]
    assert min(distances) >= debug["config"]["curb_repel_distance"]
    return anchor


def test_negative_stations_preserve_clear_rear_when_recovering_front():
    path, debug, curb = straight_case(-10, 12)
    anchor = check_recovered_path(path, debug, curb)
    assert debug["repair"]["rear_policy"] == "preserved"
    assert debug["guide_s"][0] == -10 and not debug["repair"]["resampled_at_ego"]
    np.testing.assert_array_equal(path[:anchor + 1], debug["sampled_guide"][:anchor + 1])


def test_rear_crossing_is_repaired_with_anchor_and_front_fixed():
    path, debug, curb = straight_case(-10, -6)
    anchor = check_recovered_path(path, debug, curb)
    assert debug["repair"]["rear_policy"] == "repair"
    assert np.any(np.abs(debug["offsets"][:anchor]) > 1.5)
    np.testing.assert_array_equal(path[anchor:], debug["sampled_guide"][anchor:])


def test_gap_in_sampling_across_ego_is_resampled_for_recovery():
    _, original, _ = straight_case(-9.9, -1.8, repair=False)
    assert not original["accepted"] and 0 not in original["guide_s"]
    assert any(row["distance"] == 0 and row["first_s"] < 0 < row["last_s"]
               for row in original["initial_curb_clearance"])

    path, debug, curb = straight_case(-9.9, -1.8)
    check_recovered_path(path, debug, curb)
    assert debug["repair"]["resampled_at_ego"]
    steps = np.diff(debug["guide_s"])
    assert steps.min() > 1.9 and steps.max() <= 2.0
    assert all(row["first_s"] == debug["guide_s"][row["first"]] and
               row["last_s"] == debug["guide_s"][row["last"]]
               for row in debug["initial_curb_clearance"])


def test_recovery_rejects_an_unsafe_ego_anchor():
    path, debug, _ = straight_case(-9.9, -0.3)
    assert path is None and debug["repair"]["outcome"] == "no_clear_ego_entry"
    assert debug["repair"]["ego_anchor_s_m"] == 0
    assert debug["repair"]["ego_entry_clearance_m"] < 1.5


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
