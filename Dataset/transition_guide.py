"""Reconstruct the old synthetic transition Guide without its coupled errors.

Only map topology, original world parameters, and stored ego pose are used.
GT and perception are not read or altered. Legacy data remains immutable.
"""
from dataclasses import fields
import hashlib

import numpy as np

from Scenario.build_lane_transition import (
    TransitionConfig, connection_curve, independent_guide_offsets,
)
from Scenario.build_dataset_v4 import sample_world_guide


def rebuild_transition_guide(row):
    md = row.get("metadata", {})
    if md.get("scene_type") != "lane_transition":
        return row
    if md.get("guide_start_offset_m") is not None:
        return row
    params = {f.name: md[f.name] for f in fields(TransitionConfig) if f.name in md}
    # Stable across samples, routes, poses and qualities of the same world.
    seed = int.from_bytes(hashlib.sha256(row["world_id"].encode()).digest()[:4], "little")
    start, end = independent_guide_offsets(seed, .9 if params.get("scene_mode") == "urban" else .65)
    params.update(guide_start_offset_m=start, guide_offset_m=end)
    cfg = TransitionConfig(**params)
    guide = connection_curve(cfg, md["entry_lane_index"], md["exit_lane_index"], guide=True)
    yaw = md["heading_rad"]
    ref, station = sample_world_guide(guide, np.asarray(md["ego_world_xy"]),
                                      np.array([np.cos(yaw), np.sin(yaw)]))
    return {**row, "reference_line": np.round(ref, 4).tolist(),
            "metadata": {**md, "guide_start_offset_m": start,
                         "guide_offset_m": end, "guide_start_s_m": station,
                         "guide_rebuilt": "independent_world_offsets_v1"}}
