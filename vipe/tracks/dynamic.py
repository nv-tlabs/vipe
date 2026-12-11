# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic side of the track refinement: depth layers at object boundaries, local rigidity, ray smoothing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .geometry import nanmedian, window_index

# Threads of the neighbor search and of the per-frame solves; the result does not depend on it.
THREADS = 4

# Layer switch: log-depth gap between two layers.
LAYER_GAP = 0.1
# Local rigidity: neighbors, frame stride of the neighbor search, minimum co-visible frames, pair spread scale,
# log-depth prior sigma, relative length sigma, Huber threshold, outer iterations, log-depth clamp.
RIGID_NEIGHBORS, RIGID_STRIDE, RIGID_MIN_COVISIBLE, RIGID_SPREAD = 8, 8, 8, 0.05
RIGID_SIGMA_PRIOR, RIGID_SIGMA_LENGTH, RIGID_HUBER, RIGID_ITERS, RIGID_CLAMP = 0.05, 0.03, 2.0, 3, 0.3
# Ray smoothing: relative depth and acceleration sigmas, Huber threshold, iterations.
SMOOTH_SIGMA_DEPTH, SMOOTH_SIGMA_ACCEL, SMOOTH_HUBER, SMOOTH_ITERS = 0.01, 0.01, 1.5, 5


def depth_layers(depth: np.ndarray, dynamic_maps: np.ndarray, uv: np.ndarray, frame: np.ndarray):
    """Split the depth window around each observation (frame (n,), position (n, 2)) into a near and a far layer.

    Returns whether the window holds two layers, their depths and their mean dynamic probabilities.
    """
    _, height, width = depth.shape
    yy, xx, ok = window_index(uv, height, width)
    window = np.where(ok[:, None], depth[frame[:, None], yy, xx].astype(np.float64), np.nan)
    with np.errstate(all="ignore"):
        log_depth = np.log(window)
    order = np.argsort(log_depth, -1)
    sorted_depth = np.take_along_axis(log_depth, order, -1)
    gap = np.nan_to_num(sorted_depth[:, 1:] - sorted_depth[:, :-1], nan=-1.0)
    k = gap.argmax(-1)
    two = np.take_along_axis(gap, k[:, None], -1)[:, 0] > LAYER_GAP
    low = np.arange(yy.shape[1])[None] <= k[:, None]
    probability = np.take_along_axis(dynamic_maps[frame[:, None], yy, xx].astype(np.float64), order, -1)
    finite = np.isfinite(sorted_depth)
    last = sorted_depth.shape[1] - 1

    def median(first: np.ndarray, count: np.ndarray) -> np.ndarray:
        half = count // 2
        high = np.take_along_axis(sorted_depth, np.clip(first + half, 0, last)[:, None], -1)[:, 0]
        lower = np.take_along_axis(sorted_depth, np.clip(first + half - 1, 0, last)[:, None], -1)[:, 0]
        return (np.where(count % 2 == 1, high, lower) + high) / 2

    with np.errstate(all="ignore"):
        near = np.where(two, np.exp(median(np.zeros_like(k), k + 1)), np.nan)
        far = np.where(two, np.exp(median(k + 1, (~np.isnan(sorted_depth)).sum(-1) - (k + 1))), np.nan)
        two &= np.isfinite(near) & np.isfinite(far)
        near_dynamic = np.nanmean(np.where(low & finite, probability, np.nan), -1)
        far_dynamic = np.nanmean(np.where(~low & finite, probability, np.nan), -1)
    return two, near, far, near_dynamic, far_dynamic


def _neighbor_pairs(points: np.ndarray, valid: np.ndarray):
    """Pair every track with its nearest tracks by the median 3D distance over co-visible frames."""
    n_frames, _ = valid.shape
    active = np.flatnonzero(valid.sum(0) >= RIGID_MIN_COVISIBLE)
    if len(active) < 2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((n_frames, 0), bool)
    x = np.ascontiguousarray(points[::RIGID_STRIDE][:, active].astype(np.float32).transpose(1, 0, 2))
    v = np.ascontiguousarray(valid[::RIGID_STRIDE][:, active].T)
    n = len(active)
    distance = np.full((n, n), np.inf, np.float32)
    chunk = max(1, int(2e7 // (x.shape[1] * n)) // max(1, THREADS))

    def rows(a: int) -> np.ndarray:
        # The distance matrix is symmetric: rows a .. a + chunk against the columns from a on.
        d = np.linalg.norm(x[a : a + chunk, None] - x[None, a:], axis=-1)
        m = v[a : a + chunk, None] & v[None, a:]
        return np.where(m.sum(-1) >= 2, nanmedian(np.where(m, d, np.nan), -1), np.inf)

    starts = range(0, n, chunk)
    if THREADS > 1 and len(starts) > 1:
        with ThreadPoolExecutor(THREADS) as executor:
            blocks = list(executor.map(rows, starts))
    else:
        blocks = [rows(a) for a in starts]
    for a, block in zip(starts, blocks):
        distance[a : a + chunk, a:] = block
        distance[a:, a : a + chunk] = block.T
    distance[np.arange(n), np.arange(n)] = np.inf
    kk = min(RIGID_NEIGHBORS, n - 1)
    neighbors = np.argpartition(distance, kk - 1, axis=1)[:, :kk]
    i, j = np.repeat(np.arange(n), kk), neighbors.ravel()
    keep = np.isfinite(distance[i, j])
    pairs = np.unique(np.stack([np.minimum(i, j)[keep], np.maximum(i, j)[keep]], 1), axis=0)
    i, j = active[pairs[:, 0]], active[pairs[:, 1]]
    covisible = valid[:, i] & valid[:, j]
    keep = covisible.sum(0) >= RIGID_MIN_COVISIBLE
    return i[keep], j[keep], covisible[:, keep]


def _median_over_time(values, pair, frame, n_pairs: int, n_frames: int) -> np.ndarray:
    table = np.full((n_pairs, n_frames), np.nan)
    table[pair, frame] = values
    return nanmedian(table, -1)


def _solve_frames(n_tracks: int, count, offset, i, j, a_ii, a_jj, a_ij, b_i, b_j, lam):
    """One Gauss-Newton step of the log-depth corrections of every frame that holds a pair."""
    new = lam.copy()
    diagonal = np.arange(n_tracks)
    prior = np.full(n_tracks, 1.0 / RIGID_SIGMA_PRIOR**2)

    def solve(t: int) -> np.ndarray:
        pairs = slice(offset[t], offset[t + 1])
        a, b = i[pairs], j[pairs]
        values = np.concatenate([a_ii[pairs], a_jj[pairs], a_ij[pairs], a_ij[pairs], prior])
        rows, cols = np.concatenate([a, b, a, b, diagonal]), np.concatenate([a, b, b, a, diagonal])
        hessian = coo_matrix((values, (rows, cols)), shape=(n_tracks, n_tracks)).tocsc()
        gradient = (
            np.bincount(a, b_i[pairs], n_tracks) + np.bincount(b, b_j[pairs], n_tracks) + lam[t] / RIGID_SIGMA_PRIOR**2
        )
        return np.clip(lam[t] - spsolve(hessian, gradient), -RIGID_CLAMP, RIGID_CLAMP)

    frames = np.flatnonzero(count)
    if THREADS > 1 and len(frames) > 1:
        with ThreadPoolExecutor(THREADS) as executor:
            for t, solution in zip(frames, executor.map(solve, frames)):
                new[t] = solution
    else:
        for t in frames:
            new[t] = solve(t)
    return new


def rigid_depth(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Log-depth corrections (T, N) that keep the distances between neighboring dynamic points constant."""
    n_frames, n_tracks = valid.shape
    points = np.where(valid[..., None], points, 0.0)
    i, j, covisible = _neighbor_pairs(points, valid)
    lam = np.zeros((n_frames, n_tracks))
    if len(i) == 0:
        return lam
    pair, frame = np.nonzero(covisible.T)
    distance = np.linalg.norm(points[frame, i[pair]] - points[frame, j[pair]], axis=-1)
    length = _median_over_time(distance, pair, frame, len(i), n_frames)
    with np.errstate(all="ignore"):
        deviation = _median_over_time(np.abs(distance - length[pair]), pair, frame, len(i), n_frames)
        spread = 1.4826 * deviation / np.maximum(length, 1e-9)
    w = 1.0 / (1.0 + (spread / RIGID_SPREAD) ** 2)
    ok = np.isfinite(length) & (length > 1e-6) & np.isfinite(w)
    i, j, covisible, w = i[ok], j[ok], covisible[:, ok], w[ok]
    frame, pair = np.nonzero(covisible)
    a, b, w = i[pair], j[pair], w[pair]
    flat_a, flat_b = frame * n_tracks + a, frame * n_tracks + b
    count = covisible.sum(1)
    offset = np.concatenate([[0], np.cumsum(count)])
    for _ in range(RIGID_ITERS):
        p = (points * np.exp(lam)[..., None]).reshape(-1, 3)
        pa, pb = p[flat_a], p[flat_b]
        dv = pa - pb
        norm = np.linalg.norm(dv, axis=-1)
        length = _median_over_time(norm, pair, frame, len(i), n_frames)[pair]
        distance = np.maximum(norm, 1e-9)
        s = 1.0 / (RIGID_SIGMA_LENGTH * length)
        r = (distance - length) * s
        ja = (dv * pa).sum(-1) / distance * s
        jb = -(dv * pb).sum(-1) / distance * s
        wt = w * np.where(np.abs(r) > RIGID_HUBER, RIGID_HUBER / np.abs(r), 1.0)
        lam = _solve_frames(
            n_tracks, count, offset, a, b, wt * ja * ja, wt * jb * jb, wt * ja * jb, wt * ja * r, wt * jb * r, lam
        )
        lam = np.where(valid, lam, 0.0)
    return lam


def smooth_along_ray(cam: np.ndarray, c2w: np.ndarray, wobs: np.ndarray) -> np.ndarray:
    """Smooth each track's depth along its viewing rays with a prior on the line-of-sight acceleration.

    The tracks are independent blocks of one banded system, solved once per iteration.
    """
    out = cam.copy()
    rot, cen = c2w[:, :3, :3], c2w[:, :3, 3]
    rng = np.linalg.norm(np.nan_to_num(cam), axis=-1)
    observed = wobs > 0
    track, frame = np.nonzero(observed.T)
    if len(track) < 4:
        return out
    trip = np.flatnonzero((track[2:] == track[:-2]) & (frame[2:] - frame[:-2] == 2)) + 1
    use = np.zeros(observed.shape[1], bool)
    use[track[trip]] = True
    use &= observed.sum(0) >= 4
    keep = use[track]
    if not keep.any():
        return out
    track, frame = track[keep], frame[keep]
    n = len(track)
    trip = np.flatnonzero((track[2:] == track[:-2]) & (frame[2:] - frame[:-2] == 2)) + 1
    first = np.r_[True, track[1:] != track[:-1]]
    block = np.cumsum(first) - 1
    start = np.flatnonzero(first)
    d0 = rng[frame, track]
    rho = np.einsum("tij,tj->ti", rot[frame], cam[frame, track] / d0[:, None])
    cc = cen[frame]
    ranges = np.full((len(start), int(np.diff(np.r_[start, n]).max())), np.nan)
    ranges[block, np.arange(n) - start[block]] = d0
    scale = (SMOOTH_SIGMA_ACCEL * nanmedian(ranges, -1))[block[trip]]
    lo = (rho[trip] * rho[trip - 1]).sum(1) / scale
    mid = -2.0 / scale
    hi = (rho[trip] * rho[trip + 1]).sum(1) / scale
    bb = (rho[trip] * (cc[trip - 1] - 2 * cc[trip] + cc[trip + 1])).sum(1) / scale
    wd_base = 1.0 / (SMOOTH_SIGMA_DEPTH * d0) ** 2
    d = d0.copy()
    for _ in range(SMOOTH_ITERS):
        acc = lo * d[trip - 1] + mid * d[trip] + hi * d[trip + 1] + bb
        wa = np.where(np.abs(acc) > SMOOTH_HUBER, SMOOTH_HUBER / np.maximum(np.abs(acc), 1e-12), 1.0)
        rd = (d - d0) / (SMOOTH_SIGMA_DEPTH * d0)
        wd = wd_base * np.where(np.abs(rd) > SMOOTH_HUBER, SMOOTH_HUBER / np.maximum(np.abs(rd), 1e-12), 1.0)
        # Upper banded storage of the pentadiagonal normal equations.
        ab = np.zeros((3, n))
        ab[2, trip - 1] += wa * lo * lo
        ab[2, trip] += wa * mid * mid
        ab[2, trip + 1] += wa * hi * hi
        ab[2] += wd
        ab[1, trip] += wa * lo * mid
        ab[1, trip + 1] += wa * mid * hi
        ab[0, trip + 1] += wa * lo * hi
        rhs = wd * d0
        rhs[trip - 1] += -wa * lo * bb
        rhs[trip] += -wa * mid * bb
        rhs[trip + 1] += -wa * hi * bb
        d = np.clip(solveh_banded(ab, rhs), 0.2 * d0, 5.0 * d0)
    out[frame, track] = cam[frame, track] * (d / d0)[:, None]
    return out
