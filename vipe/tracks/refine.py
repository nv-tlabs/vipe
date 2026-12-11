# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The track refinement stage: static and dynamic side, assembly, coverage of invisible observations."""

from __future__ import annotations

import warnings

import numpy as np

from vipe.priors.prior4d import Prior

from .dynamic import depth_layers, rigid_depth, smooth_along_ray
from .geometry import cam_to_world, in_image, lift, nanmedian, project, window_index
from .static import (
    DYNAMIC_THRESHOLD,
    STATIC_MIN_OBS,
    anchor_log_scale,
    static_fusion,
    static_guard,
    static_rescue,
    static_weights,
)

# Probability above which an observation counts as visible.
VISIBILITY_THRESHOLD = 0.5
# Coverage: log-depth tolerance of the visibility test and maximum interpolation gap [frames].
COVERAGE_TOLERANCE, COVERAGE_MAX_GAP = 0.1, 16


def _observations(uv, z, visibility, intrinsics, hw):
    """Camera-frame points and the weights of the observations used for fusion and smoothing."""
    finite = np.isfinite(z)
    cam = np.where(finite[..., None], lift(uv, z, intrinsics), np.nan)
    inside = (uv[..., 0] >= 0) & (uv[..., 0] <= hw[1] - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= hw[0] - 1)
    visible = np.isfinite(visibility) & (visibility >= VISIBILITY_THRESHOLD)
    return cam, (visible & inside & np.isfinite(cam).all(-1) & (cam[..., 2] > 0)).astype(np.float64)


def _static_visibility(center, intrinsics, c2w, depth, hw, need):
    """Depth test of static points at the observations ``need`` (T, n): 1 visible, 0 occluded, -1 in front of
    the surface, 2 outside the image. Returns the frames, columns and states of those observations."""
    _, height, width = depth.shape
    u, z = project(center, intrinsics, c2w)
    frame, column = np.nonzero(need)
    u, z = u[frame, column], z[frame, column]
    yy, xx, inside = window_index(u, height, width)
    window = depth[frame[:, None], yy, xx]
    finite = np.isfinite(window)
    lo, hi = np.where(finite, window, np.inf).min(1), np.where(finite, window, -np.inf).max(1)
    lo = np.where(inside & np.isfinite(lo), lo, np.nan).astype(np.float64)
    hi = np.where(inside & np.isfinite(hi), hi, np.nan).astype(np.float64)
    state = np.full(len(frame), 2, np.int8)
    ok = (z > 1e-6) & in_image(u, hw) & np.isfinite(lo) & np.isfinite(hi)
    far, near = hi * np.exp(COVERAGE_TOLERANCE), lo * np.exp(-COVERAGE_TOLERANCE)
    state[ok & (z > far)] = 0
    state[ok & (z < near)] = -1
    state[ok & (z <= far) & (z >= near)] = 1
    return frame, column, state


def _bracketed(usable: np.ndarray) -> np.ndarray:
    """Frames strictly between the first and the last usable observation of each track."""
    idx = np.arange(len(usable))[:, None]
    first = np.where(usable.any(0), usable.argmax(0), 10**6)
    last = np.where(usable.any(0), len(usable) - 1 - usable[::-1].argmax(0), -1)
    return (idx > first[None]) & (idx < last[None])


def _usable_neighbors(usable: np.ndarray):
    """Distance [frames] to the nearest usable observation of each track, and the previous and the following
    usable frame."""
    idx = np.arange(len(usable))[:, None]
    previous = np.maximum.accumulate(np.where(usable, idx, -1), 0)
    following = np.minimum.accumulate(np.where(usable, idx, 10**6)[::-1], 0)[::-1]
    gap = np.minimum(
        np.where(previous >= 0, idx - previous, 10**6), np.where(following < 10**6, following - idx, 10**6)
    )
    return gap, previous, following


def _interpolate(world, usable, need, previous, following) -> np.ndarray:
    """Linear interpolation in time between the neighboring usable frames of each track."""
    out = np.full(world.shape, np.nan)
    frame, track = np.nonzero(_bracketed(usable) & need)
    if len(frame) == 0:
        return out
    t0, t1 = previous[frame, track], following[frame, track]
    x0, x1 = world[t0, track], world[t1, track]
    with np.errstate(all="ignore"):
        slope = (x1 - x0) / (t1 - t0).astype(np.float64)[:, None]
        value = slope * (frame - t0).astype(np.float64)[:, None] + x0
    out[frame, track] = np.where((t0 == frame)[:, None], x0, value)
    return out


def refine_tracks(prior: Prior, c2w: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """World-frame 3D tracks (T, N, 3) of the prior's tracks under fixed cameras.

    Args:
        c2w: (T, 4, 4) camera-to-world poses.
        intrinsics: (T, 4) fx, fy, cx, cy.

    Points are NaN where the prior has no 3D track.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _refine_tracks(prior, c2w, intrinsics)


def _refine_tracks(prior: Prior, c2w: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    uv, z0 = prior.tracks_2d.astype(np.float64), prior.tracks_depth.astype(np.float64)
    visibility, confidence = prior.tracks_visibility, prior.tracks_confidence.astype(np.float64)
    track_dynamic = prior.tracks_dynamic.astype(np.float64)
    hw = prior.depth.shape[1:]
    depth = np.where(prior.valid, prior.depth, np.nan)
    finite = np.isfinite(z0)
    focal = float(np.sqrt(intrinsics[:, 0] * intrinsics[:, 1]).mean())
    visible = np.isfinite(visibility) & (visibility >= VISIBILITY_THRESHOLD)
    wobs = visible & in_image(uv, hw) & finite & (z0 > 0)
    with np.errstate(all="ignore"):
        observed_dynamic = np.where(wobs, track_dynamic, np.nan)
        dynamic_max = np.nan_to_num(np.nanmax(observed_dynamic, 0), nan=0.0)
        dynamic_median = np.nan_to_num(nanmedian(observed_dynamic, 0), nan=0.0)

    cam0, w0 = _observations(uv, z0, visibility, intrinsics, hw)
    center, residual, n_obs = static_fusion(cam0, c2w, w0, focal)
    weight, tau_px = static_weights(residual, n_obs, w0, track_dynamic, confidence)
    center = center.astype(np.float32).astype(np.float64)
    static = weight > 0.5
    scale = np.exp(anchor_log_scale(cam0, c2w, w0, center, static))[:, None, None]

    rescued, accepted = static_rescue(depth, uv, z0, wobs, static, dynamic_max, center, confidence, intrinsics, c2w, hw)
    guard = static_guard(uv, wobs, intrinsics, c2w, center, n_obs, tau_px, static, dynamic_max)
    center = np.where(accepted[:, None], rescued, center)
    weight = np.where(accepted | guard, 1.0, weight)
    dynamic = (dynamic_max >= DYNAMIC_THRESHOLD) & (weight <= 0.5)

    valid = wobs & dynamic[None]
    z = z0.copy()
    frame, track = np.nonzero(valid)
    if len(frame):
        two, near, far, near_dynamic, far_dynamic = depth_layers(depth, prior.dynamic, uv[frame, track], frame)
        with np.errstate(all="ignore"):
            near_is_dynamic, far_is_dynamic = near_dynamic >= DYNAMIC_THRESHOLD, far_dynamic >= DYNAMIC_THRESHOLD
        switch = two & (dynamic_median >= DYNAMIC_THRESHOLD)[track] & (near_is_dynamic | far_is_dynamic)
        z[frame[switch], track[switch]] = np.where(near_is_dynamic, near, far)[switch]
    z = z * np.exp(rigid_depth(np.where(valid[..., None], lift(uv, z, intrinsics), 0.0), valid))

    weight = weight * (n_obs >= STATIC_MIN_OBS)
    cam, w = _observations(uv, z, visibility, intrinsics, hw)
    smoothed = cam_to_world(smooth_along_ray(cam, c2w, w) * scale, c2w)
    world = weight[None, :, None] * center[None] + (1.0 - weight[None, :, None]) * smoothed
    world = np.where(w[..., None] > 0, world, cam_to_world(cam * scale, c2w))
    world = np.where(finite[..., None], world.astype(np.float32).astype(np.float64), np.nan)

    static = weight > 0.5
    usable = visible & in_image(uv, hw) & finite & np.isfinite(z) & (z > 0)
    need = finite & ~usable
    use_point = np.zeros(need.shape, bool)
    need_point = need & static[None]
    columns = np.flatnonzero(need_point.any(0))
    if len(columns):
        frame, column, state = _static_visibility(center[columns], intrinsics, c2w, depth, hw, need_point[:, columns])
        track = columns[column]
        use_point[frame, track] = (state != -1) & (_bracketed(usable)[frame, track] | (state == 1))
    observed = np.nan_to_num(np.where(usable[..., None], world, np.nan))
    world = np.where(use_point[..., None], center[None], world)
    gap, previous, following = _usable_neighbors(usable)
    interpolated = _interpolate(observed, usable, need & ~static[None], previous, following)
    interpolated = np.where((gap <= COVERAGE_MAX_GAP)[..., None], interpolated, np.nan)
    return np.where(np.isfinite(interpolated).all(-1)[..., None], interpolated, world)
