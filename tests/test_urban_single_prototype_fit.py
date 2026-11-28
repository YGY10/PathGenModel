import copy

import numpy as np
import pytest

from scene_editor import sample_guide
from scripts.prepare_urban_road_response_pilot import paired_rows
from scripts.run_urban_single_prototype_fit import select_rows, passes
from scripts.review_urban_road_response_pilot import paired_metrics


@pytest.fixture(scope='module')
def rows():
    x = np.linspace(0, 90, 901); gt = np.c_[x, -.04*x]
    raw = dict(navigation='straight', gt_path=sample_guide(gt), reference_line=sample_guide(gt+[0, .1]),
               lane_markings=[], road_boundaries=[dict(id='left', points=(gt+[0, 1.75]).tolist(), confidence=.9),
                                                  dict(id='right', points=(gt-[0, 1.75]).tolist(), confidence=.9)],
               stop_lines=[], crosswalks=[])
    return paired_rows(raw, dict(gt=gt, guide=gt+[0, .1]), 'test')['B']


def test_only_fixed_guide_three_roads_are_used(rows):
    chosen = select_rows(rows, 'test', 1)
    assert len(chosen) == 3
    assert [r['road_shift_m'] for r in chosen] == [-1, 0, 1]
    assert {r['guide_variant'] for r in chosen} == {1}
    assert len(rows) == 60


def test_changed_guide_or_missing_road_cannot_silently_change_task(rows):
    chosen = select_rows(rows, 'test', 1)
    with pytest.raises(ValueError, match='exactly three'):
        select_rows(chosen[:2], 'test', 1)
    bad = copy.deepcopy(chosen); bad[0]['reference_line'][5][1] += .2
    with pytest.raises(ValueError, match='Fixed input'):
        select_rows(bad, 'test', 1)


def test_missing_gt_or_truncated_context_is_rejected(rows):
    bad = select_rows(rows, 'test', 1)
    bad[0]['gt_valid_mask'][40] = False
    with pytest.raises(ValueError, match='valid GT'):
        select_rows(bad, 'test', 1)
    bad = select_rows(rows, 'test', 1)
    bad[0]['road_boundaries'] *= 17
    with pytest.raises(ValueError, match='truncation'):
        select_rows(bad, 'test', 1)


def test_success_requires_fit_and_response_and_exit_coverage(rows):
    chosen = select_rows(rows, 'test', 1)
    gt = np.array([r['gt_path'] for r in chosen])
    thresholds = dict(ade_m=.05, exit_lateral_mae_m=.1, gain_min=.8, gain_max=1.2)
    perfect = paired_metrics(gt, chosen)
    assert passes(perfect, thresholds)
    constant = paired_metrics(np.repeat(gt[1:2], 3, axis=0), chosen)
    assert not passes(constant, thresholds)
    for key, value in [('exit_cross_section_coverage', 2/3), ('paired_exit_gain_mean', None),
                       ('valid_response_pairs', 0), ('exit_lateral_mae_m', .2), ('ade_m', .06)]:
        assert not passes(dict(perfect, **{key:value}), thresholds)
