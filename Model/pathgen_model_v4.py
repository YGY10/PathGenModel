"""V4 adds short road segments to the V1 whole-polyline representation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from Model.pathgen_model_v1 import (
    ModelConfig as V1Config, PathGenModel as V1Model, relative_polyline_geometry,
)


@dataclass(frozen=True)
class ModelConfig(V1Config):
    architecture: str = 'v4'
    segment_m: float = 10.0

    def __post_init__(self):
        if self.architecture != 'v4' or not math.isfinite(self.segment_m) or self.segment_m <= 0:
            raise ValueError('V4 requires a positive finite segment_m')


def sample_segments(points, mask, closed, segment_m):
    """Pack open curves into [B,S,3,2] start/mid/end triples in metres.

    The input points already have a fixed sampling budget. Interpolate on
    their observed XY arc, preserving short tails and separate occluded runs.
    Closed polygons remain in the global stream only.
    """
    xy = points[..., :2]
    edge = mask[..., 1:] & mask[..., :-1]
    lengths = xy.diff(dim=2).norm(dim=-1).masked_fill(~edge, 0.)
    arc = F.pad(lengths.cumsum(-1), (1, 0))
    total = arc[..., -1].masked_fill(closed, 0.)
    counts = (total / segment_m).ceil().long()
    ends = counts.cumsum(-1)
    # Pad to the largest number of segments in this batch, independently
    # of the 32-token limit on original polylines.
    size = max(1, int(ends[:, -1].max()))
    slots = torch.arange(size, device=points.device).expand(len(points), -1).contiguous()
    valid = slots < ends[:, -1:]
    parent = torch.searchsorted(ends, slots, right=True).masked_fill(~valid, 0)
    start = (slots - (ends - counts).gather(1, parent)) * segment_m
    start = start.masked_fill(~valid, 0.)
    stop = torch.minimum(start + segment_m, total.gather(1, parent))
    stations = torch.stack((start, (start + stop) * .5, stop), dim=-1)
    batch = torch.arange(len(points), device=points.device)[:, None]
    line_arc = arc[batch, parent]
    hi = torch.searchsorted(line_arc, stations).clamp(1, xy.size(2) - 1)
    lo = hi - 1
    a = line_arc.gather(2, lo)
    ratio = ((stations - a) / (line_arc.gather(2, hi) - a).clamp_min(1e-8)).clamp(0, 1)
    left = xy[batch[..., None], parent[..., None], lo]
    right = xy[batch[..., None], parent[..., None], hi]
    samples = torch.lerp(left, right, ratio[..., None])
    return samples.masked_fill(~valid[..., None, None], 0.), parent, valid


class SegmentFusion(nn.Module):
    """Attend to local shape and the parent line context near each Guide station."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.segment_m = cfg.segment_m
        self.embed = nn.Sequential(nn.Linear(6 + cfg.attr_dim, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.nhead, batch_first=True, bias=False)
        # Near and wider context heads. The zero output projection makes
        # the initial predictor identical to the transferred V1.
        self.register_buffer('radius', torch.linspace(5., 20., cfg.nhead))
        nn.init.zeros_(self.attn.out_proj.weight)

    def forward(self, query, guide, memory, points, mask, attrs):
        samples, parent, valid = sample_segments(points, mask, attrs[..., 9] > .5, self.segment_m)
        first, centre, last = samples.unbind(2)
        batch = torch.arange(len(points), device=points.device)[:, None]
        features = torch.cat(((centre / self.segment_m).asinh(),
                              (centre - first) / self.segment_m,
                              (last - centre) / self.segment_m, attrs[batch, parent]), -1)
        local = self.norm(self.embed(features) + memory[batch, parent])
        local = local.masked_fill(~valid[..., None], 0.)
        # Empty scenes get one zero value, so no row is fully masked.
        keep = valid.clone()
        keep[:, 0] |= ~valid.any(1)
        dist2 = (guide[:, :, None] - centre[:, None]).square().sum(-1)
        bias = -.5 * dist2[:, None] / self.radius[None, :, None, None].square()
        bias = bias.masked_fill(~keep[:, None, None], -torch.inf)
        update, _ = self.attn(query, local, local, attn_mask=bias.flatten(0, 1), need_weights=False)
        return query + update


class PathGenModel(V1Model):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__(cfg or ModelConfig())
        self.segment_fusion = SegmentFusion(self.cfg)

    @classmethod
    def from_v1(cls, config: dict, state: dict) -> PathGenModel:
        V1Config(**config)
        if any(k.startswith('segment_fusion.') for k in state):
            raise ValueError('Expected a V1 checkpoint')
        model = cls(ModelConfig(**config))
        fresh = model.segment_fusion.state_dict(prefix='segment_fusion.')
        model.load_state_dict({**state, **fresh}, strict=True)
        return model

    def forward(self, bev_points, point_mask, polyline_mask, polyline_attr, guide, navigation):
        if not torch.isfinite(bev_points).all() or not torch.isfinite(guide).all():
            raise ValueError('Non-finite model input')
        if not torch.equal(polyline_mask.bool(), point_mask.any(-1)):
            raise ValueError('polyline_mask must equal point_mask.any(-1)')
        if navigation.shape != (guide.shape[0],):
            raise ValueError('navigation must be [B]')
        tokens, valid = self.polyline_encoder(bev_points, point_mask.bool(), polyline_attr)
        sentinel = self.empty_scene.expand(tokens.shape[0], -1, -1)
        key_mask = F.pad(~valid, (0, 1), value=False)
        memory = self.spatial_encoder(torch.cat([tokens, sentinel], 1), src_key_padding_mask=key_mask)
        features = self.guide_features(guide)
        query = self.query_norm(self.guide_embed(features) + self.nav_embed(navigation.long())[:, None])
        query = self.segment_fusion(query, guide, memory, bev_points, point_mask.bool(), polyline_attr)
        geometry = relative_polyline_geometry(
            bev_points, point_mask, polyline_attr[..., 9] > .5, guide, features[..., 2:4])
        attrs = polyline_attr[:, None].expand(-1, guide.shape[1], -1, -1)
        bias = self.relative_bias(torch.cat([geometry, attrs], -1)).permute(0, 3, 1, 2)
        bias = F.pad(bias, (0, 1)).masked_fill(key_mask[:, None, None], -torch.inf)
        decoded = self.decoder(query, memory, memory_mask=bias.flatten(0, 1))
        out = guide + self.residual_head(decoded)
        return torch.cat([torch.zeros_like(out[:, :1]), out[:, 1:]], 1)
