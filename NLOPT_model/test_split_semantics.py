import numpy as np
import pytest

from NLOPT_model import rebuild_guide_path_nlopt as solver


def split_segments(in_junction=False):
    return [dict(start_s=0, end_s=6, lane_type="normal", in_junction=False),
            dict(start_s=6, end_s=12, lane_type="split", in_junction=in_junction),
            dict(start_s=12, end_s=20, lane_type="normal", in_junction=False)]


def test_split_scales_use_smooth_transition_and_ignore_junction():
    stations = np.array([0, 3, 4.5, 6, 9, 12, 13.5, 15, 20])
    _, scales = solver._semantic_scales(split_segments(), stations, solver.NloptConfig())
    np.testing.assert_allclose(scales, [1, 1, .5, 0, 0, 0, .5, 1, 1])
    _, junction_scales = solver._semantic_scales(split_segments(True), stations, solver.NloptConfig())
    np.testing.assert_array_equal(junction_scales, scales)


@pytest.mark.parametrize("style", ["dashed", "solid", None])
def test_split_changes_only_explicit_dashed_repulsion(style):
    line = dict(points=[[0, .5], [20, .5]])
    if style is not None:
        line["line_style"] = style
    args = ([[0, 0], [20, 0]], [line], [[[0, -1], [20, -1]]])
    opts = dict(guide_s=[0, 20], guide_yaw=[0, 0])
    normal = solver.GuidePathProblem(*args, **opts)
    split = solver.GuidePathProblem(*args, **opts, guide_segments=split_segments())
    zero = np.zeros(len(normal.s))
    expected = split.objective(zero)[0]
    if style == "dashed":
        assert expected < normal.objective(zero)[0]
    else:
        assert expected == pytest.approx(normal.objective(zero)[0])
    base, _ = normal.constraints(zero, jacobian=False)
    actual, _ = split.constraints(zero, jacobian=False)
    assert len(actual) > 0
    np.testing.assert_array_equal(actual, base)
