# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feed-forward 4D priors: what every prior returns for a video, and the selection of a prior by name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from omegaconf import DictConfig

    from vipe.streams.base import VideoStream

PRIOR_MODELS = ("pi4",)


@dataclass
class Prior:
    """Output of a feed-forward 4D prior for a video of T frames of H x W pixels, with N tracked points.

    Raster convention: pixel centers are at integer coordinates. The center of the top-left pixel is (0, 0),
    x runs right and y runs down; ``intrinsics`` and ``tracks_2d`` are expressed in these coordinates, on the
    raster of the frames the prior was given. Cameras look along +z with x right and y down. Lengths are in
    meters, and depth, camera translations and track depths share one scale. Probabilities of 0.5 and above
    count as moving or visible.

    Attributes:
        depth: (T, H, W) float32, camera-Z depth of every pixel [m].
        valid: (T, H, W) bool, where ``depth`` is reliable. The bundle adjustment, the scale step and the track
            stage read depth only there; the exported depth is ``depth`` as it is.
        dynamic: (T, H, W) float32 in [0, 1], probability that a pixel belongs to a moving object.
        c2w: (T, 4, 4) float64, camera-to-world poses with orthonormal rotations; the first one is the identity.
        intrinsics: (T, 4) float64, fx, fy, cx, cy of every frame [px].
        tracks_2d: (T, N, 2) float32, pixel position x, y of every track in every frame.
        tracks_depth: (T, N) float64, camera-Z depth [m] of the track's 3D point in the prior's camera of that
            frame, NaN where the prior has no 3D point.
        tracks_visibility: (T, N) float32 in [0, 1], probability that the track is visible in the frame.
        tracks_confidence: (T, N) float32 in [0, 1], confidence of the tracked position.
        tracks_dynamic: (T, N) float32 in [0, 1], ``dynamic`` at the track position, NaN outside the image.

    The tracked points are the pixels of the first frame on a grid of stride ``prior.query_stride``; the
    constants of the track stage were set on a grid of stride 16. T must equal the number of frames of the
    video stream. N may be 0: no tracks are exported and the fallback skips its check on static tracks.
    """

    depth: np.ndarray
    valid: np.ndarray
    dynamic: np.ndarray
    c2w: np.ndarray
    intrinsics: np.ndarray
    tracks_2d: np.ndarray
    tracks_depth: np.ndarray
    tracks_visibility: np.ndarray
    tracks_confidence: np.ndarray
    tracks_dynamic: np.ndarray

    def shared_intrinsics(self) -> np.ndarray:
        """One fx = fy, cx, cy for the whole video."""
        focal = np.median(np.sqrt(self.intrinsics[:, 0] * self.intrinsics[:, 1]))
        cx, cy = np.median(self.intrinsics[:, 2:], axis=0)
        return np.array([focal, focal, cx, cy], dtype=np.float32)


def make_prior(model: str) -> Callable[[VideoStream, DictConfig, Path], Prior]:
    """The function that runs the 4D prior ``model`` on a video stream.

    It takes the stream, the ``prior`` section of the pipeline configuration and the directory in which the
    prior may cache its output, and returns the :class:`Prior` of that stream.
    """
    if model == "pi4":
        from .pi4 import run_pi4

        return run_pi4

    raise ValueError(f"Unknown 4D prior: {model!r}. Supported: {', '.join(PRIOR_MODELS)}")
