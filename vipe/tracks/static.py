# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static side of the track refinement: fusion to one world point per track, rescue and guard."""

from __future__ import annotations

import numpy as np

from .geometry import bilinear, cam_to_world, in_image, lift, nanmedian, project, world_to_cam

# Probability above which a track counts as dynamic.
DYNAMIC_THRESHOLD = 0.5

# Static fusion: pixel and log-depth sigmas, Huber threshold, Gauss-Newton iterations.
FUSE_SIGMA_PX, FUSE_SIGMA_DEPTH, FUSE_HUBER, FUSE_ITERS = 1.0, 0.03, 2.0, 6
# Static test: maximum dynamic probability, reprojection threshold range [px] and gain, sharpness, minimum
# observations and minimum mean tracking confidence.
STATIC_DYNAMIC, STATIC_PX_MIN, STATIC_PX_MAX, STATIC_PX_GAIN = 0.05, 1.0, 5.0, 4.0
STATIC_SHARPNESS, STATIC_MIN_OBS, STATIC_MIN_CONFIDENCE = 4.0, 5, 0.97
# Per-frame depth scale from the fused static points: minimum anchors, temporal box filter.
ANCHOR_MIN, ANCHOR_SMOOTH = 20, 9
# Static rescue: log-depth occlusion tolerance, iterations, minimum observations, share of frames seen,
# minimum image motion [px].
RESCUE_OCCLUSION, RESCUE_ITERS, RESCUE_MIN_OBS, RESCUE_MIN_SEEN, RESCUE_MIN_PARALLAX = 0.10, 3, 8, 0.8, 8.0
# Static guard: residual quantile and minimum observations.
GUARD_QUANTILE, GUARD_MIN_OBS = 0.9, 5


def static_fusion(cam: np.ndarray, c2w: np.ndarray, wobs: np.ndarray, focal: float):
    """Robust world point per track from reprojection and log-depth factors.

    Returns the points (N, 3), their median reprojection residual in pixels (N,) and observation counts (N,).
    """
    world = cam_to_world(np.nan_to_num(cam), c2w)
    with np.errstate(all="ignore"):
        center = np.nanmedian(np.where(wobs[..., None] > 0, world, np.nan), 0)
    center = np.nan_to_num(center)
    rot, cen = c2w[:, :3, :3], c2w[:, :3, 3]
    z_obs = np.where(wobs > 0, cam[..., 2], 1.0)
    ray = np.where(wobs[..., None] > 0, cam[..., :2] / z_obs[..., None], 0.0)
    rt = np.swapaxes(rot, 1, 2)
    scale = focal / FUSE_SIGMA_PX
    eye = np.eye(3)[None]
    for _ in range(FUSE_ITERS):
        y = np.einsum("tji,tmj->tmi", rot, center[None] - cen[:, None])
        z = np.maximum(y[..., 2], 1e-6)
        rx = (y[..., 0] / z - ray[..., 0]) * scale
        ry = (y[..., 1] / z - ray[..., 1]) * scale
        rd = (np.log(z) - np.log(z_obs)) / FUSE_SIGMA_DEPTH
        jx = (rt[:, None, 0, :] - (y[..., 0] / z)[..., None] * rt[:, None, 2, :]) / z[..., None] * scale
        jy = (rt[:, None, 1, :] - (y[..., 1] / z)[..., None] * rt[:, None, 2, :]) / z[..., None] * scale
        jd = np.broadcast_to(rt[:, None, 2, :] / z[..., None] / FUSE_SIGMA_DEPTH, jx.shape)
        e2 = rx**2 + ry**2
        wr = wobs * np.where(e2 > FUSE_HUBER**2, FUSE_HUBER / np.sqrt(np.maximum(e2, 1e-12)), 1.0)
        wd = wobs * np.where(np.abs(rd) > FUSE_HUBER, FUSE_HUBER / np.maximum(np.abs(rd), 1e-12), 1.0)
        a = (
            np.einsum("tm,tmi,tmj->mij", wr, jx, jx)
            + np.einsum("tm,tmi,tmj->mij", wr, jy, jy)
            + np.einsum("tm,tmi,tmj->mij", wd, jd, jd)
        )
        b = (
            np.einsum("tm,tmi,tm->mi", wr, jx, rx)
            + np.einsum("tm,tmi,tm->mi", wr, jy, ry)
            + np.einsum("tm,tmi,tm->mi", wd, jd, rd)
        )
        a = np.nan_to_num(a, posinf=0.0, neginf=0.0)
        b = np.nan_to_num(b, posinf=0.0, neginf=0.0)
        a += (1e-6 * np.trace(a, axis1=1, axis2=2) + 1e-6)[:, None, None] * eye
        center = center - np.linalg.solve(a, b[..., None])[..., 0]
    y = np.einsum("tji,tmj->tmi", rot, center[None] - cen[:, None])
    z = np.maximum(y[..., 2], 1e-6)
    err = np.sqrt(((y[..., 0] / z - ray[..., 0]) * focal) ** 2 + ((y[..., 1] / z - ray[..., 1]) * focal) ** 2)
    with np.errstate(all="ignore"):
        residual = np.nanmedian(np.where(wobs > 0, err, np.nan), 0)
    return center, np.nan_to_num(residual, nan=1e3), wobs.sum(0)


def static_weights(residual, n_obs, wobs, track_dynamic, confidence):
    """Soft static decision (N,) from the fusion residual, the prior's dynamic probability and its tracking
    confidence. Also returns the reprojection threshold [px] of the video."""
    with np.errstate(all="ignore"):
        q = np.nan_to_num(np.nanmax(np.where(wobs > 0, track_dynamic, np.nan), 0), nan=1.0)
        mean_confidence = np.nan_to_num(np.nanmean(np.where(wobs > 0, confidence, np.nan), 0), nan=0.0)
    tau_px = STATIC_PX_MAX
    low = (q < STATIC_DYNAMIC) & (n_obs >= STATIC_MIN_OBS)
    if low.sum() >= 20:
        tau_px = float(np.clip(STATIC_PX_GAIN * np.quantile(residual[low], 0.25), STATIC_PX_MIN, STATIC_PX_MAX))
    weight = (
        1.0
        / (1.0 + (q / STATIC_DYNAMIC) ** STATIC_SHARPNESS)
        / (1.0 + (residual / tau_px) ** STATIC_SHARPNESS)
        * (n_obs >= STATIC_MIN_OBS)
        * (mean_confidence >= STATIC_MIN_CONFIDENCE)
    )
    return weight.astype(np.float32).astype(np.float64), tau_px


def anchor_log_scale(cam: np.ndarray, c2w: np.ndarray, wobs: np.ndarray, center: np.ndarray, static: np.ndarray):
    """Per-frame log ratio between the range of the fused static points and the prior's range."""
    n_frames = cam.shape[0]
    out = np.zeros(n_frames)
    if static.sum() < ANCHOR_MIN:
        return out
    y = world_to_cam(np.broadcast_to(center[None, static], (n_frames, int(static.sum()), 3)), c2w)
    m = wobs[:, static] > 0
    with np.errstate(all="ignore"):
        ratio = np.linalg.norm(y, axis=-1) / np.maximum(np.linalg.norm(np.nan_to_num(cam[:, static]), axis=-1), 1e-9)
        log_ratio = np.where(m, np.log(ratio), np.nan)
        a = np.nanmedian(log_ratio, 1)
    ok = m.sum(1) >= ANCHOR_MIN
    if not ok.any():
        return out
    a = np.where(ok, a, np.nanmedian(a[ok]))
    pad = np.pad(a, (ANCHOR_SMOOTH // 2, ANCHOR_SMOOTH // 2), mode="edge")
    return np.convolve(pad, np.ones(ANCHOR_SMOOTH) / ANCHOR_SMOOTH, "valid")


def static_rescue(depth, uv, z, wobs, static, dynamic, center, confidence, intrinsics, c2w, hw):
    """Follow uncertainly tracked static points from their first pixel through the depth maps.

    Returns world points (N, 3) and which of them are consistent static points.
    """
    points, accepted = np.zeros((len(static), 3)), np.zeros(len(static), bool)
    candidates = np.flatnonzero(~static & (dynamic < STATIC_DYNAMIC) & wobs[0] & (wobs.sum(0) >= RESCUE_MIN_OBS))
    if len(candidates) == 0:
        return points, accepted
    # Per-frame log scale of the depth maps against the fused static points.
    anchors = np.flatnonzero(static)
    a = np.zeros(len(c2w))
    if len(anchors):
        u, zp = project(center[anchors], intrinsics, c2w)
        zs = bilinear(depth, u)
        with np.errstate(all="ignore"):
            ratio = np.log(np.maximum(zs, 1e-9) / np.maximum(zp, 1e-9))
            ratio = np.where(wobs[:, anchors] & np.isfinite(zs) & (zp > 1e-6), ratio, np.nan)
            a = np.where(np.isfinite(ratio).sum(1) >= ANCHOR_MIN, np.nan_to_num(nanmedian(ratio, 1), nan=0.0), 0.0)
    wobs_c, uv_c = wobs[:, candidates], uv[:, candidates]
    first = lift(uv_c[:1], np.where(wobs_c[:1], z[:1, candidates] * np.exp(-a[0]), 1.0), intrinsics[:1])
    x0 = cam_to_world(first, c2w[:1])[0]
    xc = x0.astype(np.float64)
    good = np.zeros(len(candidates), bool)
    seen = np.zeros(wobs_c.shape, bool)
    for _ in range(RESCUE_ITERS):
        u, zp = project(xc, intrinsics, c2w)
        zs = bilinear(depth, u)
        ok = np.isfinite(zs) & (zp > 1e-6)
        with np.errstate(all="ignore"):
            ratio = np.where(ok, np.log(np.maximum(zs, 1e-9) / np.maximum(zp, 1e-9)), np.nan)
            seen = ok & (np.abs(ratio - a[:, None]) < RESCUE_OCCLUSION)
            lifted = cam_to_world(lift(u, np.where(seen, zs * np.exp(-a[:, None]), 1.0), intrinsics), c2w)
            xn = nanmedian(np.where(seen[..., None], lifted, np.nan), 0)
        good = (seen.sum(0) >= RESCUE_MIN_OBS) & np.isfinite(xn).all(-1)
        xc = np.where(good[:, None], xn, xc)
    xg = np.where(good[:, None], xc, x0)
    ug = project(xg, intrinsics, c2w)[0]
    seen = seen & good[None]
    with np.errstate(all="ignore"):
        mean_confidence = np.nan_to_num(np.nanmean(np.where(wobs, confidence, np.nan), 0), nan=0.0)[candidates]
    inside = wobs_c & in_image(ug, hw)
    share = (seen & inside).sum(0) / np.maximum(inside.sum(0), 1)
    parallax = np.where(seen & inside, np.linalg.norm(ug - ug[:1], axis=-1), 0.0).max(0)
    points[candidates] = xg
    accepted[candidates] = (
        good
        & (mean_confidence < STATIC_MIN_CONFIDENCE)
        & (share >= RESCUE_MIN_SEEN)
        & (inside.sum(0) >= RESCUE_MIN_OBS)
        & (parallax >= RESCUE_MIN_PARALLAX)
    )
    return points, accepted


def static_guard(uv, wobs, intrinsics, c2w, center, n_obs, tau_px, static, dynamic):
    """Dynamic tracks that one fixed world point explains."""
    guard = np.zeros(len(static), bool)
    candidates = np.flatnonzero(~static & (dynamic >= DYNAMIC_THRESHOLD) & (n_obs >= GUARD_MIN_OBS))
    if len(candidates) == 0:
        return guard
    u, z = project(center[candidates], intrinsics, c2w)
    e = np.where(wobs[:, candidates] & (z > 1e-6), np.linalg.norm(u - uv[:, candidates], axis=-1), np.nan)
    with np.errstate(all="ignore"):
        residual = np.nan_to_num(np.nanquantile(e, GUARD_QUANTILE, axis=0), nan=1e3)
    guard[candidates] = residual <= tau_px
    return guard
