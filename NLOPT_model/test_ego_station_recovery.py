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
    assert not debug["repair"]["baseline"]["attempted"]
    assert original["repair"]["baseline"]["attempted"]
    np.testing.assert_equal(debug["initial_curb_clearance"], original["initial_curb_clearance"])
    assert debug["initial_cost"] == original["initial_cost"]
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


def test_crossing_falls_back_to_zero_start_after_recovery_fails(monkeypatch):
    original_solve = solver._solve
    calls = []

    def fail_seed_refinement(problem, offsets, *, fixed_mask=None, initial_clearance=None):
        if fixed_mask is not None:
            calls.append("recovery")
            clearance = problem.clearance_diagnostics(offsets)
            return None, dict(accepted=False, solver_status=-1, evaluations=0, solve_ms=0.0,
                              initial_curb_clearance=clearance, error="injected seed rejection")
        calls.append("baseline")
        assert not offsets.any()
        return original_solve(problem, offsets, initial_clearance=initial_clearance)

    monkeypatch.setattr(solver, "_solve", fail_seed_refinement)
    path, debug = solver.rebuild_guide_path_by_nlopt(
        [[-9.9, 0], [40, 0]], curbs=[[[-1.8, -0.04], [-1.8, 0.04]]],
        guide_s=[-9.9, 40], guide_yaw=[0, 0], config=solver.NloptConfig(joint_repair=False))
    assert calls[-1] == "baseline" and set(calls[:-1]) == {"recovery"}
    assert path is None and debug["repair"]["outcome"] == "refinement_failed"
    assert debug["repair"]["baseline"]["attempted"]


@pytest.mark.parametrize("reject_baseline", [False, True])
def test_clearance_violation_without_crossing_tries_baseline_first(monkeypatch, reject_baseline):
    original_solve = solver._solve
    calls = []

    def track_solve(problem, offsets, *, fixed_mask=None, initial_clearance=None):
        calls.append("recovery" if fixed_mask is not None else "baseline")
        path, debug = original_solve(problem, offsets, fixed_mask=fixed_mask, initial_clearance=initial_clearance)
        if fixed_mask is None and reject_baseline:
            return None, dict(debug, accepted=False, error="injected baseline rejection")
        return path, debug

    monkeypatch.setattr(solver, "_solve", track_solve)
    curb = np.array([[-2, 1], [42, 1]])
    path, debug = solver.rebuild_guide_path_by_nlopt([[0, 0], [40, 0]], curbs=[curb])
    assert min(row["distance"] for row in debug["initial_curb_clearance"]) == 1.0
    if reject_baseline:
        assert calls[0] == "baseline" and set(calls[1:]) == {"recovery"}
        assert debug["repair"]["trigger"] == "initial_clearance_violation"
        assert not debug["repair"]["baseline"]["accepted"]
        check_recovered_path(path, debug, curb)
    else:
        assert calls == ["baseline"] and path is not None
        assert debug["repair"]["outcome"] == "baseline_accepted"


def test_line_side_vote_uses_overlapping_length_instead_of_vertex_count():
    guide = [[0, 0], [30, 0]]
    dense_right = [[x, -1] for x in range(-10, 7)]
    lines = solver._traffic_lines([dense_right + [[6, 1], [30, 1], [40, 1]], [[35, 1], [40, 1]]], [])
    vote, outside = solver._line_side_votes(guide, lines)
    assert vote["overlap_length_m"] == pytest.approx(32)
    assert vote["left_ratio"] == pytest.approx(25 / 32, abs=0.01)
    assert vote["preferred_side"] == "right"
    assert outside["overlap_length_m"] == 0 and outside["left_ratio"] is None


@pytest.mark.parametrize("reject_preferred", [False, True])
def test_recovery_tries_voted_side_first_and_keeps_fallback(monkeypatch, reject_preferred):
    original_solve = solver._solve
    if reject_preferred:
        def reject_first_seed(*args, **kwargs):
            path, debug = original_solve(*args, **kwargs)
            if kwargs.get("fixed_mask") is not None and debug["offsets"][7] < 0:
                return None, dict(debug, accepted=False, error="injected preferred seed rejection")
            return path, debug

        monkeypatch.setattr(solver, "_solve", reject_first_seed)

    solid = dict(id="solid", line_style="solid", points=[[8, -0.3], [30, 0.8]])
    path, debug = solver.rebuild_guide_path_by_nlopt([[0, 0], [50, 0]], bev_lines=[solid])
    assert debug["line_side_votes"][0]["preferred_side"] == "right"
    assert path is not None and debug["repair"]["outcome"] == "recovered"
    assert min(row["distance"] for row in debug["curb_clearance"]) >= 1.0
    attempts = debug["repair"]["attempts"]
    assert attempts[0]["seed_source"] == "clearance_grid"
    if reject_preferred:
        assert [attempt["direction_misses"] for attempt in attempts] == [None, None, 1]
        assert debug["repair"]["selected_attempt"] == 2
    else:
        assert len(attempts) == 1 and attempts[0]["direction_misses"] == 0
        assert debug["repair"]["selected_attempt"] == 0


def test_clearance_grid_seed_and_refinement_stay_between_solid_and_dashed_lines():
    solid = dict(id="solid", line_style="solid", points=[[8, -0.3], [30, 0.8]])
    dashed = dict(id="dashed", line_style="dashed", points=[[4, -2.3], [49, -2.3]])
    path, debug = solver.rebuild_guide_path_by_nlopt([[0, 0], [50, 0]], bev_lines=[solid, dashed])
    assert path is not None and debug["repair"]["seed_source"] == "clearance_grid"
    assert debug["repair"]["clearance_grid"]["protected_lines"] == ["dashed"]
    assert min(row["distance"] for row in debug["curb_clearance"]) >= 1.0
    assert {row["line_id"] for row in debug["curb_clearance"]} == {"solid"}
    # The dashed line is horizontal and spans the entire avoidance area.
    for xy in (path, np.array(debug["repair"]["seed_xy"])):
        assert np.min(xy[:, 1]) > -2.3
        assert xy[10, 1] < 0


def test_joint_search_runs_when_all_local_refinements_fail(monkeypatch):
    original_solve = solver._solve
    original_joint_search = solver._joint_repair_candidates
    joint_started = False

    def begin_joint(*args):
        nonlocal joint_started
        joint_started = True
        return original_joint_search(*args)

    def fail_local_refinement(problem, offsets, *args, fixed_mask=None, initial_clearance=None):
        if fixed_mask is not None and not joint_started:
            clearance = problem.clearance_diagnostics(offsets)
            assert min(row["distance"] for row in clearance) >= problem.config.curb_repel_distance
            return None, dict(accepted=False, solver_status=-1, evaluations=0, solve_ms=0.0,
                              initial_curb_clearance=clearance, error="injected local refinement rejection")
        return original_solve(problem, offsets, *args, fixed_mask=fixed_mask, initial_clearance=initial_clearance)

    monkeypatch.setattr(solver, "_joint_repair_candidates", begin_joint)
    monkeypatch.setattr(solver, "_solve", fail_local_refinement)
    path, debug = solver.rebuild_guide_path_by_nlopt(
        [[0, 0], [40, 0]], curbs=[[[12, -0.04], [12, 0.04]], [[18, -0.04], [18, 0.04]]])
    assert path is not None and joint_started
    assert debug["repair"]["seed_source"] == "joint"
    attempts = debug["repair"]["attempts"]
    assert any(attempt["seed_source"] == "local" and not attempt["accepted"] for attempt in attempts)
    assert attempts[debug["repair"]["selected_attempt"]]["accepted"]
