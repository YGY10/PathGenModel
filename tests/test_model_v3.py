from dataclasses import asdict

import pytest
import torch

from evaluate import load_model
from Model.model_factory import build_model
from Model.pathgen_model_v1 import ModelConfig as V1Config, PathGenModel as V1
from Model.pathgen_model_v3 import ModelConfig, PathGenModel


def inputs():
    points = torch.zeros(2, 3, 4, 6)
    points[0, 0, :2, :2] = torch.tensor([[0., 2.], [10., 3.]])
    points[0, 1, :2, :2] = torch.tensor([[0., -2.], [10., -2.]])
    mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    mask[0, :2, :2] = True  # second item is an empty scene
    attrs = torch.zeros(2, 3, 10)
    attrs[0, :2, 0] = 1.
    guide = torch.stack([torch.arange(8.), torch.zeros(8)], -1).repeat(2, 1, 1)
    return points, mask, mask.any(-1), attrs, guide, torch.tensor([0, 2])


def source_model():
    torch.manual_seed(17)
    model = V1(V1Config(d_model=32, nhead=4, ff_dim=64, dropout=0.))
    # Exercise the decoder with nontrivial output and attention biases.
    torch.nn.init.normal_(model.residual_head[-1].weight, std=.1)
    torch.nn.init.normal_(model.relative_bias[-1].weight, std=.05)
    return model.eval()


def test_strict_transfer_and_checkpoint_roundtrip(tmp_path):
    source = source_model()
    cfg = asdict(source.cfg)
    model = PathGenModel.from_v1(cfg, source.state_dict()).eval()
    args = inputs()
    with torch.no_grad():
        torch.testing.assert_close(model(*args), source(*args), rtol=1e-5, atol=2e-6)
        model.local_value[-1].weight.normal_(std=.1)
    path = tmp_path/'v3.pt'
    torch.save(dict(config=dict(model=asdict(model.cfg)), model=model.state_dict()), path)
    reloaded, _ = load_model(path, 'cpu')
    assert type(reloaded) is PathGenModel and type(build_model(cfg)) is V1
    torch.testing.assert_close(reloaded(*args), model(*args))
    incomplete = source.state_dict()
    del incomplete['empty_scene']
    with pytest.raises(RuntimeError, match='empty_scene'):
        PathGenModel.from_v1(cfg, incomplete)
    with pytest.raises(ValueError, match='V1'):
        PathGenModel.from_v1(cfg, model.state_dict())


def test_local_values_are_trainable_and_respect_padding_and_empty_scene():
    source = source_model()
    model = PathGenModel.from_v1(asdict(source.cfg), source.state_dict())
    args = inputs()
    pred = model(*args)
    pred.square().mean().backward()
    assert model.local_value[-1].weight.grad.abs().sum() > 0
    torch.optim.SGD(model.local_value.parameters(), lr=.1).step()
    model.zero_grad()
    updated = model(*args)
    assert not torch.allclose(updated[0], pred[0])
    torch.testing.assert_close(updated[1], pred[1])
    assert torch.isfinite(updated).all() and (updated[:, 0] == 0).all()
    points, mask, valid, attrs, guide, nav = args
    torch.testing.assert_close(updated, model(points.masked_fill(~mask[..., None], 1000.),
        mask, valid, attrs.masked_fill(~valid[..., None], 1000.), guide, nav))
    updated.square().mean().backward()
    assert model.local_value[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_value_depends_on_query_geometry_with_content_and_logits_fixed():
    model = PathGenModel(ModelConfig(d_model=16, nhead=2, ff_dim=32, dropout=0., decoder_layers=1))
    torch.nn.init.normal_(model.local_value[-1].weight, std=.1)
    query = torch.zeros(1, 2, 16)
    memory = torch.zeros(1, 2, 16)  # one line and the sentinel
    bias = torch.zeros(2, 2, 2)
    geom = torch.zeros(1, 2, 1, 5)
    attrs = torch.zeros(1, 2, 1, 10)
    geom[0, 1, 0, 1] = 2.
    result = model._decode_local(query, memory, bias, geom, attrs)
    assert not torch.allclose(result[:, 0], result[:, 1])
    bias[:, :, 0] = -torch.inf
    masked = model._decode_local(query, memory, bias, geom, attrs)
    torch.testing.assert_close(masked[:, 0], masked[:, 1])
