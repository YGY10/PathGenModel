from pathlib import Path
import json
import pytest
from torch.utils.data import DataLoader
from scripts.train_handdrawn_pilot import training_dataset,epoch_learning_rate
from scripts.prepare_zero_pose_control import matched_schedule

ROOT=Path(__file__).resolve().parents[1]


def test_repeat_budget_matches_previous_optimizer_step_count():
    unique=list(range(120));effective=training_dataset(unique,{'train_repeat':4})
    batches=list(DataLoader(effective,batch_size=16,shuffle=False))
    assert len(batches)==30
    flat=[int(v) for b in batches for v in b]
    assert all(flat.count(v)==4 for v in unique)
    assert training_dataset(unique,{}) is unique


def test_old_logged_post_scheduler_lr_is_shifted_to_effective_epoch_lr():
    old={'learning_rate':2e-5}
    history=[dict(epoch=i,lr=2e-5 if i<6 else 1e-5) for i in range(1,10)]
    schedule=matched_schedule(old,history)
    assert schedule==[2e-5]*6+[1e-5]*3
    cfg={'epochs':9,'learning_rate_by_epoch':schedule}
    assert epoch_learning_rate(cfg,6)==2e-5
    assert epoch_learning_rate(cfg,7)==1e-5
    assert epoch_learning_rate({},1) is None
    with pytest.raises(ValueError):epoch_learning_rate({'epochs':9,'learning_rate_by_epoch':[1e-5]},1)


def test_zero_subset_has_no_inferred_labels_and_no_group_overlap():
    p=ROOT/'outputs/handdrawn_zero_pose_control/20261112_v1/audit'
    if not p.exists():pytest.skip('Prepared control data not migrated')
    rows={s:[json.loads(l) for l in (p/f'{s}.jsonl').read_text().splitlines()] for s in ['train','val']}
    assert len(rows['train'])==120 and len(rows['val'])==20
    assert not {r['prototype_family'] for r in rows['train']}&{r['prototype_family'] for r in rows['val']}
    for r in rows['train']+rows['val']:
        assert r['pose_distance_m']==0
        assert all(r['gt_valid_mask'])
    assert {r['prototype_id'] for r in rows['val']}=={'07'}
