"""Python baseline of LiteMapLaneSelector::RebuildGuidePathByNlopt.

Requires numpy and nlopt. No JSON, editor, Torch, or project imports.
Coordinates: metres, x forward, y left; yaw is in radians.

Install: python -m pip install numpy nlopt

Example:
    import numpy as np
    from rebuild_guide_path_nlopt import NloptConfig, rebuild_guide_path_by_nlopt

    guide = np.array([[0., 0.3], [10., 0.3], [20., 0.3]])
    lanes = [np.array([[-5., 1.75], [30., 1.75]]),
             np.array([[-5., -1.75], [30., -1.75]])]
    curbs = [np.array([[-5., -4.], [30., -4.]])]
    line, debug = rebuild_guide_path_by_nlopt(guide, lanes, curbs)

Set NloptConfig(record_history=True) to retain every objective evaluation's
offset vector and cost components. This is a trial history, not an accepted
iteration history. Python timing is not representative of C++ timing.

line is an (M, 2) float32 array on success, or None on failure. A rejected
candidate is available as debug['candidate_xy']; it is NOT an accepted path.
Use guide_s/guide_yaw to preserve the C++ input exactly. With XY alone,
arc length starting at zero and finite-difference headings are derived.

Port baseline: litemap_lane_selector.cc, 2026-11-29. The first solve retains
unsigned curb distance, zero crossing gradient, and zero-offset initialisation.
An optional recovery searches for feasible initial offsets after hard clearance fails.
"""

# Finite-segment geometry is adapted from the Apollo-derived LineSegment2d in
# ad-common. Copyright 2017 The Apollo Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

from dataclasses import asdict, dataclass
import math
from time import perf_counter

import numpy as np


LANE_TYPE = 2
CURB_TYPE = 4
ROAD_EDGE_MASK = 4 | 16 | 32 | 64 | 128 | 256 | 1024 | 2048 | 4096 | 8192
GEOMETRY_EPSILON = 1e-6  # HOBOT_NOA::kMathEpsilon


@dataclass
class NloptConfig:
    sample_step: float = 2.0
    min_s: float = -10.0
    max_s: float = 80.0
    max_lateral_offset: float = 4.0
    guide_weight: float = 0.5
    slope_weight: float = 6.0
    smooth_weight: float = 3000.0
    lane_repel_distance: float = 1.75
    lane_repel_weight: float = 30.0
    split_dashed_repel_scale: float = 0.0
    split_transition_m: float = 3.0
    half_vehicle_width: float = 1.0
    curb_safety_margin: float = 0.5
    curb_repel_weight: float = 35.0
    curb_margin: float = 1e-3  # Numerical buffer for all hard boundaries.
    curb_tolerance: float = 1e-5
    xtol_abs: float = 1e-5
    ftol_rel: float = 1e-5
    maxeval: int = 400
    record_history: bool = False  # objective evaluations, not SLSQP iterations
    joint_repair: bool = True  # Search a shared window after local repair misses multiple curbs.

    def __post_init__(self):
        if not math.isfinite(self.half_vehicle_width) or self.half_vehicle_width <= 0:
            raise ValueError("half_vehicle_width must be finite and positive")
        if not math.isfinite(self.curb_safety_margin) or self.curb_safety_margin < 0:
            raise ValueError("curb_safety_margin must be finite and nonnegative")

        if not math.isfinite(self.split_dashed_repel_scale) or not 0 <= self.split_dashed_repel_scale <= 1:
            raise ValueError("split_dashed_repel_scale must be in [0, 1]")
        if not math.isfinite(self.split_transition_m) or self.split_transition_m <= 0:
            raise ValueError("split_transition_m must be finite and positive")

    @property
    def curb_repel_distance(self):
        return self.half_vehicle_width + self.curb_safety_margin


def _semantic_scales(segments, stations, config):
    """Smoothly lower dashed-line repulsion around split intervals only."""
    scales = np.ones(len(stations))
    if segments is None:
        return None, scales
    if not isinstance(segments, (list, tuple)) or not 1 <= len(segments) <= 256:
        raise ValueError("guide_segments must contain 1–256 continuous intervals")
    rows, previous = [], None
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("invalid guide_segments interval")
        a, b = segment.get("start_s"), segment.get("end_s")
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (a, b)) or b <= a or
                (previous is not None and abs(a - previous) > 1e-6)):
            raise ValueError("guide_segments must be finite, continuous and nonempty")
        if segment.get("lane_type") not in ("normal", "split") or type(segment.get("in_junction")) is not bool:
            raise ValueError("invalid guide_segments attributes")
        rows.append(dict(start_s=float(a), end_s=float(b), lane_type=segment["lane_type"],
                         in_junction=segment["in_junction"]))
        previous = b
    if rows[0]["start_s"] > float(stations[0]) + 1e-6 or rows[-1]["end_s"] < float(stations[-1]) - 1e-6:
        raise ValueError("guide_segments must cover the sampled guide_s range")
    for row in rows:
        if row["lane_type"] != "split":
            continue
        # Full reduction inside; cubic smoothstep returns to normal outside
        # over split_transition_m, with continuous first derivative at both ends.
        distance = np.maximum(np.maximum(row["start_s"] - stations, stations - row["end_s"]), 0.)
        t = np.clip(distance / config.split_transition_m, 0., 1.)
        scale = config.split_dashed_repel_scale + (1 - config.split_dashed_repel_scale) * t*t*(3 - 2*t)
        scales = np.minimum(scales, scale)
    return rows, scales


def _xy(points, name):
    result = np.asarray(points, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != 2 or len(result) < 2:
        raise ValueError(f"{name}: expected at least two [x, y] points")
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: non-finite coordinate")
    return result


def _normalise_theta(theta):
    # common::NormalizeTheta uses [-pi, pi).
    pi, two_pi = np.float32(math.pi), np.float32(2 * math.pi)
    result = np.fmod(np.float32(theta + pi), two_pi)
    if result < 0:
        result = np.float32(result + two_pi)
    return np.float32(result - pi)


def resample_guide_path(guide_path, config, guide_s=None, guide_yaw=None):
    """ResampleGuidePath: interpolate supplied s/yaw, keep a short last interval.

    Only the XY-only input adapter derives s/yaw; the optimisation always uses
    the sampled guide's original normals, as the C++ implementation does.
    """
    xy = _xy(guide_path, "guide_path")
    if guide_s is None:
        guide_s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy.astype(float), axis=0).T))]
    s = np.asarray(guide_s, dtype=np.float32)
    if guide_yaw is None:
        delta = np.empty_like(xy)
        delta[0], delta[-1] = xy[1] - xy[0], xy[-1] - xy[-2]
        delta[1:-1] = (xy[2:] - xy[:-2]) * np.float32(0.5)
        guide_yaw = np.arctan2(delta[:, 1], delta[:, 0])
    yaw = np.asarray(guide_yaw, dtype=np.float32)
    if s.shape != (len(xy),) or yaw.shape != (len(xy),):
        raise ValueError("guide_s and guide_yaw must match guide_path length")
    if not np.isfinite(s).all() or not np.isfinite(yaw).all() or np.any(np.diff(s) < 0):
        raise ValueError("invalid guide s/yaw")
    step = np.float32(config.sample_step)
    start = np.maximum(s[0], np.float32(config.min_s))
    end = np.minimum(s[-1], np.float32(config.max_s))
    if not np.isfinite(step) or step <= 0 or end <= start:
        raise ValueError("invalid sampling step or guide range")
    stations, points, headings = [], [], []
    intervals = math.ceil((float(end) - float(start)) / float(step))
    grid = (end if i == intervals else np.float32(min(float(start) + i * float(step), float(end)))
            for i in range(intervals + 1))
    for station in grid:
        index = max(0, int(np.searchsorted(s, station, side="left")))
        if s[index] > station:
            index -= 1
        index = max(0, index)
        following = min(index + 1, len(s) - 1)
        ds = np.float32(s[following] - s[index])
        weight = np.float32(0) if abs(ds) <= 1e-5 else np.float32(
            np.clip(np.float32(station - s[index]) / ds, 0, 1))
        point = (np.float32(1) - weight) * xy[index] + weight * xy[following]
        a, b, w = yaw[index], yaw[following], weight
        if a > b:
            a, b, w = b, a, np.float32(1) - w
        while abs(np.float32(b - a)) > np.float32(math.pi) and b > a:
            b = np.float32(b - np.float32(2 * math.pi))
        angle = yaw[index] if abs(ds) <= 1e-5 else _normalise_theta((np.float32(1) - w) * a + w * b)
        stations.append(station)
        points.append(point)
        headings.append(angle)
        if station >= end:
            break
    stations = np.asarray(stations, dtype=np.float32)
    if np.any(np.diff(stations) <= 0):
        raise ValueError("non-increasing sampled guide s")
    return np.asarray(points, dtype=np.float32), stations, np.asarray(headings, dtype=np.float32)


@dataclass(frozen=True)
class _SegmentGeometry:
    start: np.ndarray
    end: np.ndarray
    delta: np.ndarray
    length: np.ndarray
    unit: np.ndarray
    degenerate: np.ndarray

    @classmethod
    def from_endpoints(cls, start, end):
        delta = end - start
        length = np.hypot(delta[..., 0], delta[..., 1])
        degenerate = length <= GEOMETRY_EPSILON
        unit = delta / np.where(degenerate, 1, length)[..., None]
        return cls(start, end, delta, length, unit, degenerate)

    def __getitem__(self, index):
        return _SegmentGeometry(self.start[index], self.end[index], self.delta[index],
                                self.length[index], self.unit[index], self.degenerate[index])


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _point_distance(point, segments):
    """Distance and closest point, broadcasting over points or cached segments."""
    relative = point - segments.start
    projection = np.sum(relative * segments.unit, axis=-1)
    use_start = (projection < 0) | segments.degenerate
    use_end = projection > segments.length
    nearest = segments.start + np.clip(projection, 0, segments.length)[..., None] * segments.unit
    nearest = np.where(use_start[..., None], segments.start, nearest)
    nearest = np.where((use_end & ~use_start)[..., None], segments.end, nearest)
    endpoint_delta = point - nearest
    distance = np.where(use_start | use_end, np.hypot(endpoint_delta[..., 0], endpoint_delta[..., 1]),
                        np.abs(_cross(relative, segments.unit)))
    return distance, nearest


def _nearest(point, segments):
    distances, nearest = _point_distance(point, segments)
    index = int(np.argmin(distances))  # preserve first source segment on ties
    distance = float(distances[index])
    gradient = (point - nearest[index]) / distance if distance > 0 else np.zeros(2)
    return distance, gradient, nearest[index]


def _point_in(point, segments):
    eps = GEOMETRY_EPSILON
    lower = np.minimum(segments.start, segments.end) - eps
    upper = np.maximum(segments.start, segments.end) + eps
    bounds = np.all((point >= lower) & (point <= upper), axis=-1)
    collinear = np.abs(_cross(segments.start - point, segments.end - point)) <= eps
    at_start = np.all(np.abs(point - segments.start) <= eps, axis=-1)
    return np.where(segments.degenerate, at_start, collinear & bounds)


def _proper_crossings(path, segments):
    c1 = _cross(path.delta, segments.start - path.start)
    c2 = _cross(path.delta, segments.end - path.start)
    c3 = _cross(segments.delta, path.start - segments.start)
    c4 = _cross(segments.delta, path.end - segments.start)
    crosses = (~path.degenerate & ~segments.degenerate & (c1 * c2 < -GEOMETRY_EPSILON) &
               (c3 * c4 < -GEOMETRY_EPSILON))
    return crosses, c3, c4


def _first_intersection(path, segments):
    # Search in source segment order. For a given segment, endpoint hits take
    # precedence in the same order as LineSegment2d::GetIntersect.
    endpoint_hits = np.column_stack((_point_in(segments.start, path), _point_in(segments.end, path),
                                     _point_in(path.start, segments), _point_in(path.end, segments)))
    crosses, c3, c4 = _proper_crossings(path, segments)
    hits = np.flatnonzero(np.any(endpoint_hits, axis=1) | crosses)
    if not len(hits):
        return None
    index = hits[0]
    endpoints = np.flatnonzero(endpoint_hits[index])
    if len(endpoints):
        return (segments.start[index], segments.end[index], path.start, path.end)[endpoints[0]]
    ratio = c4[index] / (c4[index] - c3[index])
    return path.start * ratio + path.end * (1 - ratio)


def segment_to_traffic_line_distance(start, end, segments):
    """CalSegmentToTrafficLineDistance; intersection deliberately has zero gradient."""
    path = _SegmentGeometry.from_endpoints(np.asarray(start), np.asarray(end))
    segments = np.asarray(segments).reshape(-1, 2, 2)
    return _segment_distance(path, _SegmentGeometry.from_endpoints(segments[:, 0], segments[:, 1]))


def _segment_distance(path, segments):
    length = float(path.length)
    if length < 1e-8:
        distance, gradient, _ = _nearest(path.start, segments)
        return distance, 0.0, gradient
    if not len(segments.start):
        return math.inf, 0.0, np.zeros(2)
    # Preserve the original double-precision normalization of the path ratio.
    length_squared = math.hypot(*path.delta)**2
    intersection = _first_intersection(path, segments)
    if intersection is not None:
        ratio = np.dot(intersection - path.start, path.delta) / length_squared
        return 0.0, float(np.clip(ratio, 0, 1)), np.zeros(2)

    from_path_start, line_at_start = _point_distance(path.start, segments)
    from_path_end, line_at_end = _point_distance(path.end, segments)
    from_line_start, path_at_start = _point_distance(segments.start, path)
    from_line_end, path_at_end = _point_distance(segments.end, path)
    distances = np.column_stack((from_path_start, from_path_end, from_line_start, from_line_end))
    # Flattening in row order preserves the first segment and first endpoint pair on ties.
    index, pair = np.unravel_index(np.argmin(distances), distances.shape)
    distance = float(distances[index, pair])
    on_path = (path.start, path.end, path_at_start[index], path_at_end[index])[pair]
    on_line = (line_at_start[index], line_at_end[index], segments.start[index], segments.end[index])[pair]
    ratio = np.dot(on_path - path.start, path.delta) / length_squared
    gradient = (on_path - on_line) / distance if distance > 0 else np.zeros(2)
    return distance, float(np.clip(ratio, 0, 1)), gradient


def _traffic_lines(bev_lines, curbs):
    result = []
    for prefix, polylines, default_type in (("lane", bev_lines, LANE_TYPE), ("curb", curbs, CURB_TYPE)):
        for i, value in enumerate(polylines):
            if isinstance(value, dict):
                points = value["points"]
                line_id = str(value.get("id", f"{prefix}_{i}"))
                line_type = int(value.get("ori_line_type", default_type))
                solid = str(value.get("line_style", "")).lower() == "solid"
                dashed = str(value.get("line_style", "")).lower() == "dashed"
            else:
                points, line_id, line_type = value, f"{prefix}_{i}", default_type
                solid = dashed = False
            if len(points) < 2 or not (line_type & (LANE_TYPE | ROAD_EDGE_MASK)):
                continue
            xy = np.asarray(points, dtype=np.float32)
            if xy.ndim != 2 or xy.shape[1] != 2:
                raise ValueError(f"{line_id}: expected [x, y] points")
            xy = xy.astype(float)
            segments = np.stack((xy[:-1], xy[1:]), axis=1)
            segments = segments[np.isfinite(segments).all(axis=(1, 2))]
            if len(segments):
                geometry = _SegmentGeometry.from_endpoints(segments[:, 0], segments[:, 1])
                result.append(dict(id=line_id, type=line_type, segments=segments,
                                   geometry=geometry, edge=bool(line_type & ROAD_EDGE_MASK),
                                   hard=bool(line_type & ROAD_EDGE_MASK) or solid, dashed=dashed))
    return result


def _line_side_votes(guide_path, lines):
    """Measure line length on either side of the original Guide's forward direction."""
    guide_xy = np.asarray(guide_path, dtype=float)
    guide = _SegmentGeometry.from_endpoints(guide_xy[:-1], guide_xy[1:])
    guide = guide[~guide.degenerate]
    votes = []
    for line in lines:
        left = right = overlap = 0.0
        if len(guide.length):
            geometry = line["geometry"]
            geometry = geometry[~geometry.degenerate]
            counts = np.ceil(geometry.length / 0.25).astype(int)
            segments = np.repeat(np.arange(len(counts)), counts)
            sample_index = np.arange(len(segments)) - np.repeat(np.cumsum(counts) - counts, counts)
            weights = geometry.length[segments] / counts[segments]
            samples = geometry.start[segments] + (sample_index + 0.5)[:, None] * weights[:, None] * geometry.unit[segments]
            for start in range(0, len(samples), 256):
                points = samples[start:start + 256]
                distance, projected = _point_distance(points[:, None, :], guide)
                nearest = np.argmin(distance, axis=1)
                delta = points - projected[np.arange(len(points)), nearest]
                forward = guide.unit[nearest]
                along = (delta * forward).sum(axis=1)
                # Exclude samples whose projection is past either end of the Guide.
                valid = ~(((nearest == 0) & (along < -GEOMETRY_EPSILON)) |
                          ((nearest == len(guide.length) - 1) & (along > GEOMETRY_EPSILON)))
                signed = _cross(forward, delta)
                weight = weights[start:start + 256]
                left += float(weight[valid & (signed > 0.10)].sum())
                right += float(weight[valid & (signed < -0.10)].sum())
                overlap += float(weight[valid].sum())

        left_ratio = left / overlap if overlap else None
        right_ratio = right / overlap if overlap else None
        neutral_ratio = max(0.0, 1 - left_ratio - right_ratio) if overlap else None
        preferred = None
        if left >= max(1.0, 0.60 * overlap):
            preferred = "right"
        elif right >= max(1.0, 0.60 * overlap):
            preferred = "left"
        votes.append(dict(line_id=line["id"], hard_boundary=line["hard"], overlap_length_m=overlap,
                          left_ratio=left_ratio, right_ratio=right_ratio, neutral_ratio=neutral_ratio,
                          preferred_side=preferred))
    return votes


class GuidePathProblem:
    """Fixed geometry/cache plus the two callbacks; useful for breakpoints."""

    def __init__(self, guide_path, bev_lines, curbs, config=None, *, guide_s=None, guide_yaw=None,
                 guide_segments=None):
        self.config = config or NloptConfig()
        cfg = self.config
        xy, s, yaw = resample_guide_path(guide_path, cfg, guide_s, guide_yaw)
        self.guide, self.s, self.yaw = xy.astype(float), s, yaw
        if guide_segments is not None and guide_s is None:
            raise ValueError("guide_segments require explicit guide_s in the same station frame")
        self.guide_segments, self.dashed_repel_scales = _semantic_scales(guide_segments, s.astype(float), cfg)
        self.normals = np.column_stack((-np.sin(yaw), np.cos(yaw))).astype(float)
        ds = np.diff(s.astype(float))
        self.station_weights = 0.5 * (np.r_[0, ds] + np.r_[ds, 0])
        self.inverse_steps = np.r_[0, 1 / ds]
        self.second_coefficients = np.zeros((len(s), 3))
        for i in range(1, len(s) - 1):
            left, right = 2 / (ds[i - 1] * (ds[i - 1] + ds[i])), 2 / (ds[i] * (ds[i - 1] + ds[i]))
            self.second_coefficients[i] = [left, -(left + right), right]
        self.lines = _traffic_lines(bev_lines, curbs)
        for line in self.lines:
            line["clearance"] = cfg.curb_repel_distance if line["edge"] else cfg.half_vehicle_width
        self.active_segments = []
        self.curb_queries = []
        for i, point in enumerate(self.guide):
            active_lines = []
            for j, line in enumerate(self.lines):
                radius = cfg.curb_repel_distance if line["edge"] else cfg.lane_repel_distance
                indices = np.flatnonzero(_point_distance(point, line["geometry"])[0] <=
                                         cfg.max_lateral_offset + radius + 1e-6)
                active_lines.append(indices)
                if line["hard"]:
                    indices = np.flatnonzero(_point_distance(point, line["geometry"])[0] <=
                                             cfg.max_lateral_offset + line["clearance"] + cfg.curb_margin + 1e-6)
                    if len(indices):
                        self.curb_queries.append((i, i, j, indices))
                    if i > 0:
                        midpoint = 0.5 * (self.guide[i - 1] + point)
                        radius = (cfg.max_lateral_offset + line["clearance"] + cfg.curb_margin +
                                  0.5 * np.linalg.norm(point - self.guide[i - 1]))
                        edge_indices = np.flatnonzero(_point_distance(midpoint, line["geometry"])[0] <= radius)
                        if len(edge_indices):
                            self.curb_queries.append((i - 1, i, j, edge_indices))
            self.active_segments.append(active_lines)

    def positions(self, offsets, *, output_float=False):
        xy = self.guide + np.asarray(offsets)[:, None] * self.normals
        return xy.astype(np.float32) if output_float else xy

    def objective(self, offsets):
        """CalGuidePathObjective -> total, analytic gradient, per-point four costs."""
        cfg, count = self.config, len(self.s)
        offsets = np.asarray(offsets, dtype=float)
        gradient, costs = np.zeros(count), np.zeros((count, 4))
        points = self.positions(offsets)
        for i in range(count):
            weight, offset = self.station_weights[i], offsets[i]
            costs[i, 0] = cfg.guide_weight * weight * offset * offset
            gradient[i] += 2 * cfg.guide_weight * weight * offset
            if i > 0:
                delta = offset - offsets[i - 1]
                slope = delta * self.inverse_steps[i]
                costs[i, 1] = cfg.slope_weight * delta * slope
                gradient[i - 1] -= 2 * cfg.slope_weight * slope
                gradient[i] += 2 * cfg.slope_weight * slope
            if 0 < i < count - 1:
                coefficients = self.second_coefficients[i]
                second = np.sum(coefficients[:, None] * points[i - 1:i + 2], axis=0)
                costs[i, 2] = cfg.smooth_weight * weight * np.dot(second, second)
                gradient[i - 1:i + 2] += (2 * cfg.smooth_weight * weight * coefficients *
                                        (self.normals[i - 1:i + 2] @ second))
            for j, indices in enumerate(self.active_segments[i]):
                if not len(indices):
                    continue
                line = self.lines[j]
                distance, distance_gradient, _ = _nearest(points[i], line["geometry"][indices])
                radius = cfg.curb_repel_distance if line["edge"] else cfg.lane_repel_distance
                repel_weight = cfg.curb_repel_weight if line["edge"] else cfg.lane_repel_weight
                if line["dashed"] and not line["hard"]:
                    repel_weight *= self.dashed_repel_scales[i]
                violation = radius - distance
                if violation > 0:
                    costs[i, 3] += repel_weight * weight * violation * violation
                    gradient[i] -= 2 * repel_weight * weight * violation * np.dot(distance_gradient, self.normals[i])
        # Preserve the C++ component-wise sum order rather than mixing components.
        return float(sum(costs.sum(axis=0))), gradient, costs

    def _curb_distances(self, points):
        path_segments = _SegmentGeometry.from_endpoints(points[:-1], points[1:])
        for first, last, line, indices in self.curb_queries:
            segments = self.lines[line]["geometry"][indices]
            if first == last:
                distance, direction, _ = _nearest(points[first], segments)
                ratio = 0.0
            else:
                distance, ratio, direction = _segment_distance(path_segments[first], segments)
            yield first, last, line, distance, ratio, direction

    def constraints(self, offsets, *, jacobian=True, output_float=False):
        """R + margin - distance <= 0, including every complete connecting segment."""
        points = self.positions(offsets, output_float=output_float).astype(float)
        values = np.empty(len(self.curb_queries))
        gradient = np.zeros((len(values), len(self.s))) if jacobian else None
        for k, (first, last, line, distance, ratio, direction) in enumerate(self._curb_distances(points)):
            values[k] = self.lines[line]["clearance"] + self.config.curb_margin - distance
            if jacobian:
                gradient[k, first] -= (1 - ratio) * np.dot(direction, self.normals[first])
                gradient[k, last] -= ratio * np.dot(direction, self.normals[last])
        return values, gradient

    def clearance_diagnostics(self, offsets):
        points = self.positions(offsets, output_float=True).astype(float)
        rows = []
        for first, last, line, distance, _, _ in self._curb_distances(points):
            rows.append(dict(first=first, last=last, first_s=float(self.s[first]), last_s=float(self.s[last]),
                             line_id=self.lines[line]["id"], line_type=self.lines[line]["type"],
                             distance=distance, required_clearance_m=self.lines[line]["clearance"],
                             violation=max(0.0, self.lines[line]["clearance"] - distance)))
        return rows


def _solve(problem, offsets, fixed_prefix=0, *, fixed_mask=None, initial_clearance=None):
    import nlopt

    begin = perf_counter()
    cfg = problem.config
    initial_cost = problem.objective(offsets)[0]
    if not np.isfinite(initial_cost):
        raise ValueError("invalid initial objective")
    if initial_clearance is None:
        initial_clearance = problem.clearance_diagnostics(offsets)
    history = []
    optimizer = nlopt.opt(nlopt.LD_SLSQP, len(offsets))
    lower = np.full(len(offsets), -cfg.max_lateral_offset, dtype=float)
    upper = np.full(len(offsets), cfg.max_lateral_offset, dtype=float)
    lower[:fixed_prefix] = upper[:fixed_prefix] = offsets[:fixed_prefix]
    if fixed_mask is not None:
        lower[fixed_mask] = upper[fixed_mask] = offsets[fixed_mask]
    optimizer.set_lower_bounds(lower)
    optimizer.set_upper_bounds(upper)
    optimizer.set_xtol_abs(cfg.xtol_abs)
    optimizer.set_ftol_rel(cfg.ftol_rel)
    optimizer.set_maxeval(cfg.maxeval)
    callback_error = []

    def objective(values, grad):
        # Also retain the latest trial if NLopt raises; Python optimise() copies x.
        last_values[:] = values
        try:
            total, gradient, costs = problem.objective(values)
            if not np.isfinite(total) or not np.isfinite(gradient).all():
                raise ValueError("invalid guide path objective")
            if grad.size:
                grad[:] = gradient
            if cfg.record_history:
                history.append(dict(evaluation=len(history) + 1, offsets=values.copy(),
                                    cost=total, cost_terms=costs.sum(axis=0)))
            return total
        except Exception as error:
            callback_error.append(str(error))
            raise

    def curbs_callback(result, values, grad):
        constraints, jacobian = problem.constraints(values, jacobian=bool(grad.size))
        result[:] = constraints
        if grad.size:
            grad[:] = jacobian

    optimizer.set_min_objective(objective)
    if problem.curb_queries:
        optimizer.add_inequality_mconstraint(curbs_callback, [cfg.curb_tolerance] * len(problem.curb_queries))
    last_values = offsets.copy()
    raw_status, status, error, accepted = None, -1, "", False
    solve_start = perf_counter()
    cost, max_violation = math.inf, math.inf if problem.curb_queries else 0.0
    try:
        offsets = optimizer.optimize(offsets)
        raw_status = optimizer.last_optimize_result()
        cost = optimizer.last_optimum_value()
        if (not np.isfinite(cost) or
                (not problem.curb_queries and cost > initial_cost + 1e-6 * max(1.0, initial_cost))):
            raise RuntimeError("invalid solve result")
        clearance = problem.clearance_diagnostics(offsets)
        max_violation = max((row["violation"] for row in clearance), default=0.0)
        if max_violation > 0:
            raise RuntimeError("hard boundary clearance constraint violated")
        status, accepted = raw_status, True
    except Exception as exception:
        raw_status = optimizer.last_optimize_result()
        # For a solver exception there is no returned final iterate. Keep the last
        # evaluated trial for diagnosis only, without calling it the C++ final x.
        if raw_status < 0:
            offsets = last_values.copy()
        error = callback_error[-1] if callback_error else str(exception)
        cost = math.inf
    solve_ms = (perf_counter() - solve_start) * 1000
    candidate_cost, gradient, point_costs = problem.objective(offsets)
    diagnostics = dict(
        accepted=accepted, status=status, solver_status=raw_status, error=error,
        evaluations=optimizer.get_numevals(), initial_cost=initial_cost, final_cost=cost,
        candidate_cost=candidate_cost, solve_ms=solve_ms,
        total_ms=(perf_counter() - begin) * 1000, nlopt_version=nlopt.__version__,
        sampled_guide=problem.guide.copy(), guide_s=problem.s.copy(), guide_yaw=problem.yaw.copy(),
        guide_segments=problem.guide_segments, dashed_repel_scales=problem.dashed_repel_scales.copy(),
        offsets=offsets.copy(), candidate_xy=problem.positions(offsets, output_float=True),
        gradient=gradient, point_costs=point_costs,
        cost_term_names=("guide", "slope", "smooth", "repel"),
        initial_curb_clearance=initial_clearance,
        curb_clearance=problem.clearance_diagnostics(offsets), max_curb_violation=max_violation,
        curb_constraints=len(problem.curb_queries), history=history,
        config={**asdict(cfg), "curb_repel_distance": cfg.curb_repel_distance},
    )
    return (diagnostics["candidate_xy"].copy() if accepted else None), diagnostics


def _repair_candidates(problem, initial_clearance, crossings, fixed, query_signs, direction_misses):
    """Search in whole-curve offset space, using hard clearance to screen seeds."""
    cfg = problem.config
    stations = problem.s.astype(float)
    starts = np.array([row["first"] for row in initial_clearance])
    ends = np.array([row["last"] for row in initial_clearance])
    link = starts != ends
    steps = np.diff(stations)
    beam_width, rounds = 4, 4
    visited = set()
    feasible = []

    def score(offsets):
        values, _ = problem.constraints(offsets, jacobian=False, output_float=True)
        excess = np.maximum(values - cfg.curb_tolerance, 0)
        blocked_length = steps[np.unique(starts[link & (excess > 0)])].sum()
        rank = (excess.max(), blocked_length, np.dot(excess, excess), np.dot(offsets, offsets))
        return rank, offsets, excess

    zero = np.zeros(len(stations))
    beam = [score(zero)]
    visited.add(zero.tobytes())
    for round_index in range(rounds):
        scales = (0.375, 0.625, 1.) if round_index == 0 else (0.1875, 0.375, 0.625, 1.)
        proposals = []
        for _, offsets, excess in beam:
            worst = int(np.argmax(excess))
            signs = (-1, 1) if query_signs[worst] < 0 else (1, -1)
            amplitudes = [sign * scale * cfg.max_lateral_offset for scale in scales for sign in signs]
            blocked = np.zeros(len(stations), dtype=bool)
            for first, last in zip(starts[excess > 0], ends[excess > 0]):
                blocked[first:last + 1] = True
            open_before = np.flatnonzero(~blocked[:starts[worst]])
            open_after = np.flatnonzero(~blocked[ends[worst] + 1:])
            left = open_before[-1] + 1 if len(open_before) else 0
            right = ends[worst] + open_after[0] if len(open_after) else len(stations) - 1
            center = (stations[left] + stations[right]) / 2
            half_span = (stations[right] - stations[left]) / 2
            worst_center = (stations[starts[worst]] + stations[ends[worst]]) / 2
            bumps = [(center, half_span + 2 * cfg.sample_step),
                     (center, half_span + 4 * cfg.sample_step)]
            if abs(worst_center - center) >= cfg.sample_step:
                bumps.append((worst_center, 4 * cfg.sample_step))

            for center_s, radius in bumps:
                fraction = np.minimum(np.abs(stations - center_s) / radius, 1)
                bump = 0.5 * (1 + np.cos(np.pi * fraction))
                bump[fixed] = 0
                for amplitude in amplitudes:
                    trial = offsets + amplitude * bump
                    if np.max(np.abs(trial)) > cfg.max_lateral_offset:
                        continue
                    signature = np.round(trial, 8).tobytes()
                    if signature in visited:
                        continue
                    visited.add(signature)
                    ranked = score(trial)
                    if ranked[0][0] == 0:
                        feasible.append(((direction_misses(trial), problem.objective(trial)[0]), trial))
                    else:
                        proposals.append(ranked)

        if feasible or not proposals:
            break
        beam = []
        for item in sorted(proposals, key=lambda item: item[0]):
            if all(np.max(np.abs(item[1] - other[1])) >= 0.25 for other in beam):
                beam.append(item)
                if len(beam) == beam_width:
                    break

    # Keep a fallback bypass when it differs in direction at the original crossings.
    modes = {}
    for _, offsets in sorted(feasible, key=lambda item: item[0]):
        mode = tuple(np.sign(offsets[row["first"]] + offsets[row["last"]]) for row in crossings)
        modes.setdefault(mode, offsets)
    return list(modes.values())[:2], len(visited) - 1, len(feasible)


def _clear_link_mask(starts, ends, curb, clearance):
    """Test a batch of path links against one set of nearby curb segments."""
    path = _SegmentGeometry.from_endpoints(starts[:, None, :], ends[:, None, :])
    blocked, _, _ = _proper_crossings(path, curb)
    for points, segments in ((path.start, curb), (path.end, curb), (curb.start, path), (curb.end, path)):
        blocked |= _point_distance(points, segments)[0] < clearance
    return ~np.any(blocked, axis=1)


def _joint_layers(problem, first, last, grid, point_queries, link_queries, fixed):
    """Connect local normal-offset options while keeping the unchanged entry and exit."""
    guide = problem.guide
    options = []
    connections = []
    checked_links = 0
    for i in range(first, last + 1):
        outside_window = (i == first and first > 0) or (i == last and last < len(guide) - 1)
        offsets = np.zeros(1) if fixed[i] or outside_window else grid
        xy = (guide[i] + offsets[:, None] * problem.normals[i]).astype(np.float32).astype(float)
        safe = np.ones(len(offsets), dtype=bool)
        for curb, clearance in point_queries[i]:
            safe &= np.all(_point_distance(xy[:, None, :], curb)[0] >= clearance, axis=1)
        offsets, xy = offsets[safe], xy[safe]
        if not len(xy):
            return None, None, checked_links
        if i == first:
            options.append(offsets)
            previous_xy = xy
            continue
        # Each row contains the destinations reachable from one previous offset.
        links = np.ones((len(previous_xy), len(xy)), dtype=bool)
        checked_links += links.size
        for curb, clearance in link_queries[i - 1]:
            sources, destinations = np.nonzero(links)
            # Bound temporary memory for dense perception polylines.
            batch_size = max(1, 16384 // len(curb.start))
            for k in range(0, len(sources), batch_size):
                a, b = sources[k:k + batch_size], destinations[k:k + batch_size]
                links[a, b] = _clear_link_mask(previous_xy[a], xy[b], curb, clearance)
        reachable = links.any(axis=0)
        if not reachable.any():
            return None, None, checked_links
        connections.append(links[:, reachable])
        options.append(offsets[reachable])
        previous_xy = xy[reachable]
    return options, connections, checked_links


def _joint_offsets(options, connections, station_steps, cfg, alternative=None, required_signs=None):
    """Propagate joint offset and slope costs forward, then recover one seed."""
    required_signs = {} if required_signs is None else required_signs
    if alternative is not None:
        required_signs = {**required_signs, alternative[0]: -alternative[1]}
    costs = cfg.guide_weight * options[0]**2
    if 0 in required_signs:
        costs[options[0] * required_signs[0] <= 0] = np.inf
    parents = []
    for i, (links, step) in enumerate(zip(connections, station_steps), start=1):
        previous, current = options[i - 1], options[i]
        cost = costs[:, None] + cfg.slope_weight * (current - previous[:, None])**2 / step
        cost += cfg.guide_weight * step * current**2
        cost[~links] = np.inf
        # For equal costs, favor the smaller displacement rather than the first
        # signed grid entry, so reversing the geometry does not introduce a bias.
        preference = np.argsort(np.abs(previous), kind="stable")
        predecessor = preference[np.argmin(cost[preference], axis=0)]
        costs = cost[predecessor, np.arange(len(current))]
        if i in required_signs:
            costs[current * required_signs[i] <= 0] = np.inf
        if not np.isfinite(costs).any():
            return None
        parents.append(predecessor)

    preference = np.argsort(np.abs(options[-1]), kind="stable")
    index = int(preference[np.argmin(costs[preference])])
    offsets = np.empty(len(options))
    for i in range(len(options) - 1, -1, -1):
        offsets[i] = options[i][index]
        if i:
            index = parents[i - 1][index]
    return offsets


def _joint_repair_candidates(problem, initial, crossings, fixed, *, preferred=None, protected=()):
    """Search connected offsets for all conflicting curbs in one local window."""
    cfg = problem.config
    violated = [row for row in initial
                if row["distance"] < row["required_clearance_m"] + cfg.curb_margin]
    earliest = min(row["first"] for row in violated)
    anchors_before = np.flatnonzero(fixed[:earliest + 1])
    first = max(0, earliest - 4, int(anchors_before[-1]) if len(anchors_before) else 0)
    last = min(len(problem.s) - 1, max(row["last"] for row in violated) + 4)
    repair = dict(window_start_s_m=float(problem.s[first]), window_end_s_m=float(problem.s[last]),
                  grid_steps_m=[], candidate_links_checked=0, outcome="no_feasible_seed")
    point_queries = [[] for _ in problem.s]
    link_queries = [[] for _ in problem.s]
    for a, b, line, indices in problem.curb_queries:
        if first <= a <= b <= last:
            queries = point_queries if a == b else link_queries
            queries[a].append((problem.lines[line]["geometry"][indices],
                               problem.lines[line]["clearance"] + cfg.curb_margin))
    for geometry in protected:
        for i in range(first, last):
            start, end = problem.guide[i:i + 2]
            radius = cfg.max_lateral_offset + 0.5 * np.linalg.norm(end - start) + GEOMETRY_EPSILON
            nearby = _point_distance(0.5 * (start + end), geometry)[0] <= radius
            if nearby.any():
                link_queries[i].append((geometry[nearby], GEOMETRY_EPSILON))
    required_signs = {i - first: sign for i, sign in preferred.items()} if preferred else {}
    alternate_pivots = () if preferred else sorted({row["last"] - first for row in crossings})
    station_steps = np.diff(problem.s[first:last + 1].astype(float))
    limit = cfg.max_lateral_offset
    for divisions in (16, 32, 80):
        grid = np.linspace(-limit, limit, 2 * divisions + 1)
        grid[divisions] = 0
        repair["grid_steps_m"].append(limit / divisions)
        options, links, checked = _joint_layers(problem, first, last, grid, point_queries, link_queries, fixed)
        repair["candidate_links_checked"] += checked
        if options is None:
            continue
        joint = _joint_offsets(options, links, station_steps, cfg, required_signs=required_signs)
        if joint is None:
            continue
        paths = [joint]
        # Keep a second geometric branch when it can bypass an original crossing
        # on the opposite side, with its own feasible connecting segments.
        for pivot in alternate_pivots:
            sign = np.sign(joint[pivot])
            if sign and np.any(options[pivot] * sign < 0):
                second = _joint_offsets(options, links, station_steps, cfg, alternative=(pivot, sign))
                if second is not None:
                    paths.append(second)
                    break

        seeds = []
        for path in paths:
            seed = np.zeros(len(problem.s))
            seed[first:last + 1] = path
            values, _ = problem.constraints(seed, jacobian=False, output_float=True)
            if np.max(values) <= cfg.curb_tolerance:
                seeds.append(seed)
        if seeds:
            repair["outcome"] = "feasible_seed"
            return seeds, repair
    return [], repair


def _refine_repair_seeds(problem, seeds, repair, fixed, seed_source, direction_misses, protected=()):
    best_path, best_debug = None, None
    best_rank = (math.inf, math.inf)
    for seed in sorted(seeds, key=direction_misses):
        path, debug = _solve(problem, seed, fixed_mask=fixed)
        misses = direction_misses(debug["offsets"]) if path is not None else None
        error = debug["error"]
        if path is not None and seed_source == "clearance_grid":
            xy = path.astype(float)
            if misses or any(not _clear_link_mask(xy[:-1], xy[1:], geometry, GEOMETRY_EPSILON).all()
                             for geometry in protected):
                path, error = None, "refinement left the preferred corridor"
        repair["attempts"].append(dict(seed_source=seed_source,
                                       accepted=path is not None, status=debug["solver_status"],
                                       evaluations=debug["evaluations"], solve_ms=debug["solve_ms"],
                                       min_seed_clearance_m=min((row["distance"] for row in debug["initial_curb_clearance"]),
                                                                default=None),
                                       direction_misses=misses,
                                       error=error))
        if path is not None and (misses, debug["final_cost"]) < best_rank:
            best_rank = (misses, debug["final_cost"])
            best_path, best_debug = path, debug
            repair["selected_attempt"] = len(repair["attempts"]) - 1
            repair["seed_source"] = seed_source
            repair["seed_xy"] = problem.positions(seed, output_float=True).tolist()
    return best_path, best_debug


def _preferred_corridor(problem, probes):
    """Keep the nearest previously uncrossed dashed line on the voted side."""
    preferred, neighbors = {}, set()
    for _, _, pivot, sign in probes.values():
        if preferred.get(pivot, sign) != sign:
            return {}, []
        preferred[pivot] = sign
        nearest = (math.inf, None)
        if problem.dashed_repel_scales[pivot] < 1.0:
            continue
        for index, line in enumerate(problem.lines):
            if line["hard"] or not line["dashed"]:
                continue
            geometry = line["geometry"]
            distance, _, point = _nearest(problem.guide[pivot], geometry)
            lateral = (point - problem.guide[pivot]) @ problem.normals[pivot]
            if distance < min(nearest[0], problem.config.max_lateral_offset) and sign * lateral > 0:
                if _clear_link_mask(problem.guide[:-1], problem.guide[1:], geometry, GEOMETRY_EPSILON).all():
                    nearest = (distance, index)
        if nearest[1] is not None:
            neighbors.add(nearest[1])
    return preferred, sorted(neighbors)


def _has_clearance_violation(rows, config):
    return any(row["distance"] < row["required_clearance_m"] + config.curb_margin - config.curb_tolerance
               for row in rows)


def _recover_crossing(problem, initial, trigger, line_votes):
    repair = dict(attempted=True, trigger=trigger, fixed_prefix_points=0, fixed_station_indices=[], attempts=[])
    cfg = problem.config
    violated = [row for row in initial if row["distance"] < row["required_clearance_m"] + cfg.curb_margin]
    crossings = [row for row in initial if row["distance"] == 0]
    if not crossings:
        # Near-boundary failures also need a bypass hypothesis without a crossing.
        crossings = [min(violated, key=lambda row: row["distance"])]

    signs = {"left": 1, "right": -1, None: 0}
    query_signs = [signs[line_votes[line]["preferred_side"]] for _, _, line, _ in problem.curb_queries]
    # Count each conflicted boundary once, at its worst initial clearance.
    probes = {}
    for (first, last, line, _), row, sign in zip(problem.curb_queries, initial, query_signs):
        clearance = row["distance"] - row["required_clearance_m"]
        if sign and clearance < cfg.curb_margin and (line not in probes or clearance < probes[line][0]):
            probes[line] = (clearance, first, last, sign)
    repair["preferred_boundaries"] = [line_votes[line]["line_id"] for line in probes]

    def direction_misses(offsets):
        return sum(bool(sign * (offsets[first] + offsets[last]) <= 0) for _, first, last, sign in probes.values())

    # Optimise the Guide itself: every station, including both endpoints,
    # is free. s=0 has no special relationship to the ego origin.
    fixed = np.zeros(len(problem.s), dtype=bool)

    started = perf_counter()
    preferred, neighbors = _preferred_corridor(problem, probes) if cfg.joint_repair and probes else ({}, [])
    repair.update(candidates_checked=0, feasible_candidates=0, search_ms=0.0)
    if preferred:
        protected = [problem.lines[i]["geometry"] for i in neighbors]
        seeds, search = _joint_repair_candidates(problem, initial, crossings, fixed,
                                                 preferred=preferred, protected=protected)
        search.update(protected_lines=[problem.lines[i]["id"] for i in neighbors],
                      search_ms=(perf_counter() - started) * 1000)
        repair.update(clearance_grid=search, feasible_candidates=len(seeds), search_ms=search["search_ms"])
        path, debug = _refine_repair_seeds(problem, seeds, repair, fixed, "clearance_grid", direction_misses, protected)
        if path is not None:
            repair["outcome"] = "recovered"
            return path, debug, repair

    started = perf_counter()
    seeds, checked, feasible = _repair_candidates(problem, initial, crossings, fixed, query_signs, direction_misses)
    repair["candidates_checked"] = checked
    repair["feasible_candidates"] += feasible
    repair["search_ms"] += (perf_counter() - started) * 1000
    best_path, best_debug = _refine_repair_seeds(problem, seeds, repair, fixed, "local", direction_misses)

    if best_path is None and cfg.joint_repair and violated:
        # Also use the existing grid search when local bumps miss a narrow
        # feasible corridor, even if only one boundary initially violates clearance.
        joint_start = perf_counter()
        seeds, repair["joint"] = _joint_repair_candidates(problem, initial, crossings, fixed)
        repair["joint"]["search_ms"] = (perf_counter() - joint_start) * 1000
        repair["search_ms"] += repair["joint"]["search_ms"]
        repair["feasible_candidates"] += len(seeds)
        best_path, best_debug = _refine_repair_seeds(problem, seeds, repair, fixed, "joint", direction_misses)

    repair["outcome"] = "refinement_failed" if repair["attempts"] else "no_feasible_seed"
    if best_path is not None:
        repair["outcome"] = "recovered"
    return best_path, best_debug, repair


def rebuild_guide_path_by_nlopt(
        guide_path, bev_lines=(), curbs=(), *, guide_s=None, guide_yaw=None, config=None,
        repair_crossings=True, guide_segments=None):
    """Return (optimised_xy_or_None, diagnostics), without modifying any input.

    guide_path is N x 2 XY in the ego frame. bev_lines/curbs are lists of
    K x 2 polylines or dicts containing points and optional id/ori_line_type.
    They correspond to C++ valid_lines AFTER FilterVisionLines. Optional
    guide_s/guide_yaw preserve the original C++ Guide fields.

    Optional guide_segments use the SAME station frame as explicit guide_s.
    Split intervals lower only dashed-line soft repulsion, with smooth transitions;
    in_junction is retained for diagnostics and does not change optimisation.

    An initial crossing triggers recovery before the zero-start solve. An initial
    clearance violation without a crossing triggers recovery if the zero-start solve fails.
    All Guide stations remain free, including endpoints. There is no ego
    connection check, fixed ego anchor, or special resampling at s=0.
    Solid lane markings (line_style="solid") share hard-boundary recovery
    with curbs. Their clearance is half_vehicle_width; curbs add
    curb_safety_margin. Missing styles retain the previous soft-only behavior.
    Recovery first tries a clearance grid when line votes give a preferred side.
    NloptConfig(joint_repair=False) uses the local recovery alone.
    Pass repair_crossings=False for the original single-start
    branch. Failure returns None and diagnostics.
    """
    begin = perf_counter()
    bev_lines, curbs = tuple(bev_lines), tuple(curbs)
    problem = GuidePathProblem(guide_path, bev_lines, curbs, config, guide_s=guide_s, guide_yaw=guide_yaw,
                               guide_segments=guide_segments)
    line_votes = _line_side_votes(guide_path, problem.lines)
    zero = np.zeros(len(problem.s))
    initial = problem.clearance_diagnostics(zero) if repair_crossings else None
    initial_crossing = initial is not None and any(row["distance"] == 0 for row in initial)
    path, debug = None, None
    repair = dict(attempted=False, outcome="no_initial_clearance_violation" if repair_crossings else "disabled",
                  candidates_checked=0, feasible_candidates=0, attempts=[])
    baseline = dict(attempted=False, accepted=None, solver_status=None, error="", evaluations=0, solve_ms=0.0)
    if initial_crossing:
        path, debug, repair = _recover_crossing(problem, initial, "initial_crossing", line_votes)

    if path is None:
        path, debug = _solve(problem, zero, initial_clearance=initial)
        baseline.update({key: debug[key] for key in ("accepted", "solver_status", "error", "evaluations", "solve_ms")},
                        attempted=True)
        if path is not None:
            repair["outcome"] = "baseline_accepted"
        elif initial is not None and not initial_crossing and _has_clearance_violation(initial, problem.config):
            path, recovered_debug, repair = _recover_crossing(problem, initial, "initial_clearance_violation", line_votes)
            if path is not None:
                debug = recovered_debug

    if repair["outcome"] == "recovered":
        debug.update(initial_curb_clearance=initial, initial_cost=problem.objective(zero)[0])
    repair["baseline"] = baseline
    debug.update(total_ms=(perf_counter() - begin) * 1000, repair=repair, line_side_votes=line_votes,
                 guide_frame_source="provided" if guide_s is not None and guide_yaw is not None else "partly_or_fully_derived")
    return path, debug
