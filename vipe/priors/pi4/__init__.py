# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViPE adapter for Pi4, a feed-forward 4D prior (``pipeline.prior.model=pi4``).

Pi4 runs in its own Python environment and is never imported here: ``prepare_pi4_cache`` hands the frames to
``worker.py`` and reads its output back as a :class:`vipe.priors.prior4d.Prior`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from vipe.priors.depth.moge2.geometry_numpy import solve_optimal_focal_shift
from vipe.priors.depth.moge2.geometry_torch import normalized_view_plane_uv
from vipe.priors.prior4d import Prior
from vipe.streams.base import VideoStream
from vipe.tracks.geometry import bilinear

from .cache import Pi4Cache, Pi4Config, prepare_pi4_cache

__all__ = ["Pi4Cache", "Pi4Config", "load_pi4_prior", "prepare_pi4_cache", "run_pi4"]

# Pi4 confidence below which depth is not used.
CONFIDENCE_THRESHOLD = 0.05
# Pi4 confidence above which a pixel enters the focal length estimate.
FOCAL_CONFIDENCE = 0.1
# Threads that read the cached frames.
LOAD_THREADS = 8


def recover_intrinsics(points: np.ndarray, confidence: np.ndarray, model_hw, input_hw) -> np.ndarray:
    """fx, fy, cx, cy of every frame in the input raster, by MoGe's ``recover_focal_shift``.

    Pi4 predicts no intrinsics. As the Pi3 authors recommend, the focal length is the one that best projects the
    camera-frame point map onto the pixel grid, with the principal point at the image center. ``points`` (T,S,S,3)
    and ``confidence`` (T,S,S) are the nearest samples of the model raster on which ``recover_focal_shift`` solves.
    """
    height, width = model_hw
    size = points.shape[1]
    rows, cols = ((np.arange(size) * (side / size)).astype(np.int64) for side in (height, width))
    uv = normalized_view_plane_uv(width, height).numpy()[rows][:, cols]
    focal = np.ones(len(points))
    for index, mask in enumerate(confidence > FOCAL_CONFIDENCE):
        if mask.sum() >= 2:
            _, focal[index] = solve_optimal_focal_shift(uv[mask], points[index][mask])
    # The focal length is relative to half the diagonal of the model raster.
    focal = focal * 0.5 * np.hypot(height, width)
    scale_y, scale_x = input_hw[0] / height, input_hw[1] / width
    center_x, center_y = (input_hw[1] - 1) / 2, (input_hw[0] - 1) / 2
    return np.stack(
        [focal * scale_x, focal * scale_y, np.full_like(focal, center_x), np.full_like(focal, center_y)], -1
    )


def load_pi4_prior(cache: Pi4Cache) -> Prior:
    n_frames = len(cache)
    first = cache.frame(0)
    shape = (n_frames, *first["depth"].shape)
    depth, confidence, dynamic = (np.empty(shape, np.float32) for _ in range(3))
    c2w = np.empty((n_frames, 4, 4))
    focal_points = np.empty((n_frames, *first["focal_points"].shape), np.float32)
    focal_confidence = np.empty((n_frames, *first["focal_confidence"].shape), np.float32)

    def load(index: int) -> None:
        frame = first if index == 0 else cache.frame(index)
        depth[index], confidence[index] = frame["depth"], frame["confidence"]
        dynamic[index] = frame["dynamic_probability"]
        c2w[index] = frame["c2w"]
        focal_points[index], focal_confidence[index] = frame["focal_points"], frame["focal_confidence"]

    with ThreadPoolExecutor(LOAD_THREADS) as executor:
        list(executor.map(load, range(n_frames)))
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence >= CONFIDENCE_THRESHOLD)

    tracks = cache.tracks()
    w2c = np.linalg.inv(c2w)
    tracks_3d = tracks["tracks_3d"].astype(np.float64)
    tracks_depth = (np.einsum("tij,tnj->tni", w2c[:, :3, :3], tracks_3d) + w2c[:, None, :3, 3])[..., 2]

    # Pi4's rotations are only approximately orthonormal.
    u, _, vt = np.linalg.svd(c2w[:, :3, :3])
    c2w[:, :3, :3] = u @ vt
    c2w = np.linalg.inv(c2w[0]) @ c2w

    return Prior(
        depth=depth,
        valid=valid,
        dynamic=dynamic,
        c2w=c2w,
        intrinsics=recover_intrinsics(
            focal_points, focal_confidence, cache.manifest["model_shape"][:2], cache.manifest["input_shape"][:2]
        ),
        tracks_2d=tracks["tracks_2d"],
        tracks_depth=tracks_depth,
        tracks_visibility=tracks["visibility"],
        tracks_confidence=tracks["tracking_confidence"],
        tracks_dynamic=bilinear(dynamic, tracks["tracks_2d"]).astype(np.float32),
    )


def run_pi4(stream: VideoStream, cfg: DictConfig, cache_dir: Path) -> Prior:
    """Run Pi4 on the stream in its own Python environment, or reuse its cached output."""

    def frames():
        for frame in stream:
            rgb = frame.rgb.detach().float().cpu().numpy()
            yield np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    cache = prepare_pi4_cache(
        frames(),
        cache_dir / stream.name(),
        Pi4Config(image_size=cfg.image_size, query_stride=cfg.query_stride),
        python_executable=cfg.pi4.python or os.environ.get("PI4_PYTHON"),
        pi4_root=cfg.pi4.root or os.environ.get("PI4_ROOT"),
        weights=cfg.pi4.weights or os.environ.get("PI4_CHECKPOINT"),
    )
    if len(cache) != len(stream):
        raise ValueError("Pi4 cache and video stream have different frame counts")
    return load_pi4_prior(cache)
