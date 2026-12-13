from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from evaluate import load_model
from Model.pathgen_model_v1 import ModelConfig as ConfigV1, PathGenModel as V1
from Model.pathgen_model_v4 import ModelConfig, PathGenModel, sample_segments


def example():
    p = torch.zeros(2, 3, 4, 6)
    mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    p[0, 0, :3, :2] = torch.tensor([[0., 0.], [6., 0.], [6., 17.]])
    mask[0, 0, :3] = True
    p[0, 1, :2, 0] = torch.tensor([2., 6.])
    mask[0, 1, :2] = True
    attrs = torch.zeros(2, 3, 10)
    guide = torch.stack([torch.arange(10.), torch.zeros(10)], -1).repeat(2, 1, 1)
    return p, mask, mask.any(-1), attrs, guide, torch.tensor([1, 2])


def test_segments_use_arc_and_preserve_tails():
    p, mask, valid, attrs, _, _ = example()
    samples, parent, keep = sample_segments(p, mask, attrs[..., 9].bool(), 10.)
    assert parent[0].tolist() == [0, 0, 0, 1]
    assert keep[0].all() and not keep[1].any()
    torch.testing.assert_close(samples[0, 0], torch.tensor([[0., 0.], [5., 0.], [6., 4.]]))
    torch.testing.assert_close(samples[0, 2, :, 1], torch.tensor([14., 15.5, 17.]))
    assert not sample_segments(p, mask, valid, 10.)[-1].any()
    with pytest.raises(ValueError):
        ModelConfig(segment_m=0)


def test_transfer_training_and_reload(tmp_path):
    torch.manual_seed(42)
    base = V1(ConfigV1(d_model=32, ff_dim=64, dropout=0.)).eval()
    torch.nn.init.normal_(base.residual_head[-1].weight, std=.1)
    cfg = asdict(base.cfg)
    model = PathGenModel.from_v1(cfg, base.state_dict()).eval()
    args = example()
    out = model(*args)
    torch.testing.assert_close(out, base(*args), atol=0., rtol=0.)
    optimizer = torch.optim.AdamW(model.segment_fusion.parameters(), lr=.001)
    out.square().mean().backward()
    assert model.segment_fusion.attn.out_proj.weight.grad.abs().sum() > 0
    optimizer.step()
    model.zero_grad()
    updated = model(*args)
    assert not torch.allclose(updated[0], out[0])
    torch.testing.assert_close(updated[1], out[1])
    assert torch.isfinite(updated).all() and (updated[:, 0] == 0).all()
    updated.square().mean().backward()
    assert model.segment_fusion.embed[0].weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    p, mask, valid, attr, guide, nav = args
    torch.testing.assert_close(updated, model(p.masked_fill(~mask[..., None], 999.),
        mask, valid, attr.masked_fill(~valid[..., None], 999.), guide, nav))
    empty = model(p*0, mask & False, valid & False, attr*0, guide, nav)
    assert torch.isfinite(empty).all()
    path = tmp_path/'v4.pt'
    torch.save(dict(config=dict(model=asdict(model.cfg)), model=model.state_dict()), path)
    restored, _ = load_model(path, 'cpu')
    assert type(restored) is PathGenModel
    torch.testing.assert_close(restored(*args), updated)
    with pytest.raises(ValueError):
        PathGenModel.from_v1(cfg, model.state_dict())
    incomplete = base.state_dict()
    del incomplete['empty_scene']
    with pytest.raises(RuntimeError, match='empty_scene'):
        PathGenModel.from_v1(cfg, incomplete)


def test_matched_control():
    root = Path(__file__).resolve().parents[1]/'configs'
    control = json.loads((root/'train_urban_response_v2_w002.json').read_text())
    cfg = json.loads((root/'train_urban_road_pairs_v4.json').read_text())
    assert cfg['output_dir'] != control['output_dir']
    assert cfg == dict(control, architecture='v4', output_dir=cfg['output_dir'])
