# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera geometry, map sampling and order statistics shared by the track refinement."""

from __future__ import annotations

import numpy as np

# Radius [px] of the depth window read around an observation.
WINDOW_RADIUS = 2


def cam_to_world(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return np.einsum("tij,tmj->tmi", c2w[:, :3, :3], points) + c2w[:, None, :3, 3]


def world_to_cam(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return np.einsum("tji,tmj->tmi", c2w[:, :3, :3], points - c2w[:, None, :3, 3])


def in_image(uv: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return (
        np.isfinite(uv).all(-1)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] <= hw[1] - 1)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] <= hw[0] - 1)
    )


def lift(uv: np.ndarray, z: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    x = (uv[..., 0] - intrinsics[:, None, 2]) / intrinsics[:, None, 0] * z
    y = (uv[..., 1] - intrinsics[:, None, 3]) / intrinsics[:, None, 1] * z
    return np.stack([x, y, z], -1)


def project(points: np.ndarray, intrinsics: np.ndarray, c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local = world_to_cam(np.broadcast_to(points, (len(c2w),) + points.shape[-2:]), c2w)
    z = local[..., 2]
    zs = np.where(np.abs(z) > 1e-9, z, 1e-9)
    u = local[..., 0] / zs * intrinsics[:, None, 0] + intrinsics[:, None, 2]
    v = local[..., 1] / zs * intrinsics[:, None, 1] + intrinsics[:, None, 3]
    return np.stack([u, v], -1), z


def bilinear(maps: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample (T, H, W) maps at (T, N, 2) positions; NaN outside the image or next to an invalid pixel."""
    n_frames, height, width = maps.shape
    x, y = uv[..., 0], uv[..., 1]
    ok = np.isfinite(uv).all(-1) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = xs - x0, ys - y0
    t = np.repeat(np.arange(n_frames)[:, None], uv.shape[1], 1)
    value = (
        maps[t, y0, x0] * (1 - fx) * (1 - fy)
        + maps[t, y0, x1] * fx * (1 - fy)
        + maps[t, y1, x0] * (1 - fx) * fy
        + maps[t, y1, x1] * fx * fy
    )
    return np.where(ok, value, np.nan).astype(np.float64)


def window_index(uv: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows and columns (n, (2R+1)^2) of the clamped window around the nearest pixel of each (n, 2) position,
    and whether that pixel is inside the image."""
    ok = np.isfinite(uv).all(-1)
    x = np.rint(np.where(ok, uv[..., 0], 0.0)).astype(int)
    y = np.rint(np.where(ok, uv[..., 1], 0.0)).astype(int)
    ok &= (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    y, x = np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)
    offsets = np.arange(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
    dy, dx = (offset.ravel() for offset in np.meshgrid(offsets, offsets, indexing="ij"))
    return np.clip(y[:, None] + dy[None], 0, height - 1), np.clip(x[:, None] + dx[None], 0, width - 1), ok


def nanmedian(values: np.ndarray, axis: int) -> np.ndarray:
    """np.nanmedian along one axis of values without infinities, by a plain sort."""
    ordered = np.ascontiguousarray(np.moveaxis(values, axis, -1))
    if ordered is values or np.shares_memory(ordered, values):
        ordered = ordered.copy()
    ordered.sort(axis=-1)
    n = ordered.shape[-1]
    count = n - np.isnan(ordered).sum(-1)
    half = count // 2
    high = np.take_along_axis(ordered, np.minimum(half, n - 1)[..., None], -1)[..., 0]
    low = np.take_along_axis(ordered, np.maximum(half - 1, 0)[..., None], -1)[..., 0]
    low = np.where(count % 2 == 1, high, low)
    return np.where(count > 0, (low + high) / 2, np.nan)
