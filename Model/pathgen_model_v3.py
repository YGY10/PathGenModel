"""PathGen V3: add local, Guide-relative geometry to cross-attention values.

V1 encoder, attention logits, navigation and XY residuals are preserved. Each
head reads a different slice of the local value for each (station, line) pair.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from Model.pathgen_model_v1 import (
    ModelConfig as V1Config, PathGenModel as V1Model, relative_polyline_geometry,
)


@dataclass(frozen=True)
class ModelConfig(V1Config):
    architecture: str = 'v3'

    def __post_init__(self):
        if self.architecture != 'v3':
            raise ValueError('Expected architecture=v3')


class PathGenModel(V1Model):
    def __init__(self, cfg: ModelConfig | None = None):
        cfg = ModelConfig() if cfg is None else cfg
        super().__init__(cfg)
        d = cfg.d_model
        # Shared across decoder layers. Start with the original XY predictor
        # when transferring a trained checkpoint, then learn local corrections.
        self.local_value = nn.Sequential(
            nn.Linear(5 + cfg.attr_dim, d // 2), nn.GELU(),
            nn.Linear(d // 2, d, bias=False))
        nn.init.zeros_(self.local_value[-1].weight)

    @classmethod
    def from_v1(cls, config: dict, state: dict) -> PathGenModel:
        """Strict transfer: only the new value branch gets fresh parameters."""
        V1Config(**config)  # Reject other architectures, including Guide-SL.
        model = cls(ModelConfig(**config))
        if any(k.startswith('local_value.') for k in state):
            raise ValueError('Expected a V1 checkpoint')
        local = model.local_value.state_dict(prefix='local_value.')
        model.load_state_dict({**state, **local}, strict=True)
        return model

    def _decode_local(self, query: torch.Tensor, memory: torch.Tensor,
                      bias: torch.Tensor, geometry: torch.Tensor,
                      attrs: torch.Tensor) -> torch.Tensor:
        """Pre-norm decoder with query-specific additions to per-head values."""
        # Compress large distances while retaining sign and near-field resolution.
        features = torch.cat([geometry[..., :3].asinh(), geometry[..., 3:], attrs], dim=-1)
        local = self.local_value(features).unflatten(-1, (self.cfg.nhead, -1))
        x = query
        for layer in self.decoder.layers:
            norm = layer.norm1(x)
            x = x + layer.dropout1(layer.self_attn(norm, norm, norm, need_weights=False)[0])
            attn = layer.multihead_attn
            content, weights = attn(layer.norm2(x), memory, memory, attn_mask=bias,
                                    need_weights=True, average_attn_weights=False)
            # The MHA weights include masking and attention dropout. The last
            # column is the empty-scene sentinel, which has no local geometry.
            extra = torch.einsum('bhql,bqlhd->bqhd', weights[..., :-1], local).flatten(2)
            # W_out(sum a * (V + local)) + b. Content already includes b.
            x = x + layer.dropout2(content + F.linear(extra, attn.out_proj.weight))
            ff = layer.dropout(layer.activation(layer.linear1(layer.norm3(x))))
            x = x + layer.dropout3(layer.linear2(ff))
        return x

    def forward(self, bev_points: torch.Tensor, point_mask: torch.Tensor,
                polyline_mask: torch.Tensor, polyline_attr: torch.Tensor,
                guide: torch.Tensor, navigation: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(bev_points).all() or not torch.isfinite(guide).all():
            raise ValueError('Non-finite model input')
        if polyline_mask.shape != point_mask.shape[:2]:
            raise ValueError('polyline_mask must be [B,L]')
        if not torch.equal(polyline_mask.bool(), point_mask.any(-1)):
            raise ValueError('polyline_mask must equal point_mask.any(-1)')
        if navigation.ndim != 1 or navigation.shape[0] != guide.shape[0]:
            raise ValueError('navigation must be [B]')
        tokens, valid = self.polyline_encoder(bev_points, point_mask.bool(), polyline_attr)
        # Add a never-masked learned sentinel. This makes all-empty BEV batches safe.
        sentinel = self.empty_scene.expand(tokens.shape[0], -1, -1)
        memory = torch.cat([tokens, sentinel], dim=1)
        key_mask = torch.cat([~valid, torch.zeros(valid.shape[0], 1,
                          device=valid.device, dtype=torch.bool)], dim=1)
        memory = self.spatial_encoder(memory, src_key_padding_mask=key_mask)
        guide_features = self.guide_features(guide)
        query = self.query_norm(self.guide_embed(guide_features) +
                                self.nav_embed(navigation.long()).unsqueeze(1))
        geometry = relative_polyline_geometry(
            bev_points, point_mask, polyline_attr[..., 9] > .5,
            guide, guide_features[..., 2:4])
        attrs = polyline_attr[:, None].expand(-1, guide.shape[1], -1, -1)
        bias = self.relative_bias(torch.cat([geometry, attrs], dim=-1))
        # [B,Q,L,H] -> [B*H,Q,L+1]. Sentinel has no geometric bias.
        bias = bias.permute(0, 3, 1, 2)
        bias = F.pad(bias, (0, 1), value=0.)
        bias = bias.masked_fill(key_mask[:, None, None, :], float('-inf'))
        bias = bias.reshape(-1, guide.shape[1], memory.shape[1])
        decoded = self._decode_local(query, memory, bias, geometry, attrs)
        residual = self.residual_head(decoded)
        out = guide + residual
        # No in-place mutation; first path station has exactly zero XY.
        return torch.cat([torch.zeros_like(out[:, :1]), out[:, 1:]], dim=1)
