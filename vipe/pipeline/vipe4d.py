# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViPE4DPipeline (``pipeline=vipe4d``).

Per input video:

1. a feed-forward 4D prior (``prior.model``) predicts depth, camera poses, a dynamic-probability mask and point
   tracks;
2. ViPE's dense bundle adjustment runs with the prior's depth, its dynamic mask and its intrinsics as a
   Gaussian prior, and returns camera poses and intrinsics;
3. the cameras fall back to the prior's if they fail the checks of :func:`check_cameras`;
4. the camera translation is rescaled to the scale of the prior's depth, which is exported unchanged;
5. the prior's tracks are lifted to world-frame 3D tracks with the final cameras (:mod:`vipe.tracks`).
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from scipy.ndimage import gaussian_filter1d

from vipe.priors.prior4d import Prior, make_prior
from vipe.slam.interface import SLAMOutput
from vipe.slam.system import SLAMSystem
from vipe.streams.base import (
    AssignAttributesProcessor,
    FrameAttribute,
    MultiviewVideoList,
    ProcessedVideoStream,
    StreamProcessor,
    VideoFrame,
    VideoStream,
)
from vipe.tracks import refine_tracks
from vipe.tracks.refine import VISIBILITY_THRESHOLD
from vipe.tracks.static import DYNAMIC_THRESHOLD
from vipe.utils import io
from vipe.utils.cameras import CameraType
from vipe.utils.geometry import se3_matrix_to_se3
from vipe.utils.visualization import save_projection_video

from . import AnnotationPipelineOutput, Pipeline

logger = logging.getLogger(__name__)

# Maximum ratio of the prior's smoothed focal length over the video, and the smoothing sigma [frames].
MAX_ZOOM, ZOOM_SIGMA = 1.569, 2.0
# Maximum |log| ratio between the optimized and the prior's focal length.
MAX_FOCAL_LOG_RATIO = 0.6
# Maximum ratio of the static tracks' transfer residual under the optimized cameras to that under the prior's.
MAX_TRANSFER_RATIO = 7.65
# Maximum disagreement of the translation direction, in units of the prior's positional jitter.
MAX_TRANSLATION_DISAGREEMENT = 13.3
# Segments per video and their minimum length [frames]; also the baseline of the relative translation.
N_SEGMENTS, MIN_SEGMENT = 8, 8
# Static tracks: minimum observations per track and tracks per segment.
MIN_OBS, MIN_TRACKS = 8, 8
# A translation direction is defined when the displacement exceeds this many times the positional jitter.
MIN_DISPLACEMENT = 4.0


def _segment_edges(n_frames: int) -> np.ndarray:
    n_segments = max(1, min(N_SEGMENTS, n_frames // MIN_SEGMENT))
    return np.round(np.linspace(0, n_frames, n_segments + 1)).astype(int)


def _zoom(intrinsics: np.ndarray) -> float:
    log_focal = gaussian_filter1d(np.log(np.sqrt(intrinsics[:, 0] * intrinsics[:, 1])), ZOOM_SIGMA, mode="nearest")
    return float(np.exp(log_focal.max() - log_focal.min()))


def _transfer(uv, fit, predict, intrinsics, c2w, diagonal):
    """Triangulate each track from its ``fit`` observations and return the pixel residual of its ``predict``
    observations. A point behind the camera counts as the image diagonal."""
    rot, centers = c2w[:, :3, :3], c2w[:, :3, 3]
    magnitude = max(float(np.abs(centers).max()), 1e-300)
    centers = centers - centers.mean(0)
    spread = np.sqrt((centers**2).sum(1).mean())
    static_camera = spread < 1e-9 * magnitude
    centers = np.zeros_like(centers) if static_camera else centers / spread
    x = (uv[..., 0] - intrinsics[:, None, 2]) / intrinsics[:, None, 0]
    y = (uv[..., 1] - intrinsics[:, None, 3]) / intrinsics[:, None, 1]
    rays = np.stack([x, y, np.ones_like(x)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    d = np.einsum("tij,tmj->tmi", rot, rays)
    w = fit.astype(np.float64)
    # Homogeneous point minimizing the distance to the fit rays.
    dd = np.einsum("tm,tmi,tmj->mij", w, d, d)
    a = np.eye(3)[None] * w.sum(0)[:, None, None] - dd
    dc = np.einsum("tmi,ti->tm", d, centers)
    qc = centers[:, None, :] - d * dc[..., None]
    bq = np.einsum("tm,tmi->mi", w, qc)
    s = np.einsum("tm,tm->m", w, (centers**2).sum(1)[:, None] - dc**2)
    system = np.zeros((uv.shape[1], 4, 4))
    system[:, :3, :3] = a
    system[:, :3, 3] = -bq
    system[:, 3, :3] = -bq
    system[:, 3, 3] = s + (1e6 * max(float(w.sum()), 1.0) if static_camera else 0.0)
    point = np.linalg.eigh(system)[1][:, :, 0]
    local = np.einsum("tji,tmj->tmi", rot, point[None, :, :3] - point[None, :, 3:4] * centers[:, None, :])
    sign = np.sign((np.sign(local[..., 2]) * w).sum(0))
    sign[sign == 0] = 1.0
    local = local * sign[None, :, None]
    z = local[..., 2]
    with np.errstate(all="ignore"):
        px = intrinsics[:, None, 0] * local[..., 0] / z + intrinsics[:, None, 2]
        py = intrinsics[:, None, 1] * local[..., 1] / z + intrinsics[:, None, 3]
        error = np.hypot(px - uv[..., 0], py - uv[..., 1])
    error = np.where((z > 0) & np.isfinite(error), np.minimum(error, diagonal), diagonal)
    return np.where(predict, error, np.nan)


def _transfer_residuals(prior: Prior, c2w: np.ndarray, intrinsics: np.ndarray):
    """Residuals (T, M) of the prior's static tracks under the given cameras and under the prior's, each
    observation predicted by the half of its track that does not contain it. None with too few tracks."""
    height, width = prior.depth.shape[1:]
    uv = prior.tracks_2d.astype(np.float64)
    ok = (
        (prior.tracks_visibility >= VISIBILITY_THRESHOLD)
        & np.isfinite(uv).all(-1)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] <= width - 1)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] <= height - 1)
    )
    dynamic = np.where(ok.any(0), np.max(np.where(ok, prior.tracks_dynamic.astype(np.float64), -np.inf), 0), 1.0)
    ok = ok[:, dynamic < DYNAMIC_THRESHOLD]
    uv = np.where(ok[..., None], uv[:, dynamic < DYNAMIC_THRESHOLD], 0.0)
    n_obs = ok.sum(0)
    first = ok & ((np.cumsum(ok, 0) - 1) < (n_obs // 2)[None])
    second = ok & ~first
    use = n_obs >= MIN_OBS
    if use.sum() < MIN_TRACKS:
        return None
    uv, first, second = uv[:, use], first[:, use], second[:, use]
    diagonal = float(np.hypot(height, width))
    residuals = []
    for k, pose in ((intrinsics, c2w), (prior.intrinsics, prior.c2w)):
        forward = _transfer(uv, first, second, k, pose, diagonal)
        backward = _transfer(uv, second, first, k, pose, diagonal)
        residuals.append(np.where(second, forward, backward).astype(np.float32))
    return residuals


def _translation_disagreement(c2w: np.ndarray, prior_c2w: np.ndarray):
    """Lateral offset between the relative translations of both trajectories over a fixed baseline, in units
    of the prior's positional jitter. Returns the middle frame and the value (NaN where undefined) per window."""
    n_frames, baseline = len(c2w), MIN_SEGMENT
    if n_frames <= baseline:
        return None
    centers, prior_centers = c2w[:, :3, 3], prior_c2w[:, :3, 3]
    jitter = float(
        np.median(np.linalg.norm(prior_centers[1:-1] - 0.5 * (prior_centers[:-2] + prior_centers[2:]), axis=1))
    )
    sigma = max(jitter / np.sqrt(1.5), 1e-12)
    i = np.arange(n_frames - baseline)
    j = i + baseline
    step = np.einsum("nji,nj->ni", c2w[i, :3, :3], centers[j] - centers[i])
    prior_step = np.einsum("nji,nj->ni", prior_c2w[i, :3, :3], prior_centers[j] - prior_centers[i])
    length, prior_length = np.linalg.norm(step, axis=1), np.linalg.norm(prior_step, axis=1)
    moving = prior_length > MIN_DISPLACEMENT * jitter
    if moving.sum() >= 3:
        scale = float(np.median(length[moving] / prior_length[moving]))
    else:
        scale = _path_length(centers) / max(_path_length(prior_centers), 1e-12)
    scale = scale if np.isfinite(scale) and scale > 1e-9 else 1.0
    with np.errstate(all="ignore"):
        direction = step / np.maximum(length, 1e-300)[:, None]
        along = (prior_step * direction).sum(1)
        lateral = np.where(along >= 0, np.linalg.norm(prior_step - along[:, None] * direction, axis=1), prior_length)
    defined = moving & (length / scale > MIN_DISPLACEMENT * jitter)
    return i + baseline // 2, np.where(defined, lateral / (np.sqrt(2.0) * sigma), np.nan)


def _path_length(centers: np.ndarray) -> float:
    if len(centers) <= MIN_SEGMENT:
        return float(np.linalg.norm(centers[-1] - centers[0]))
    return float(np.linalg.norm(centers[MIN_SEGMENT::MIN_SEGMENT] - centers[:-MIN_SEGMENT:MIN_SEGMENT], axis=1).sum())


def check_cameras(prior: Prior, c2w: np.ndarray, intrinsics: np.ndarray) -> bool:
    """Whether the optimized cameras pass all checks against the prior. Logs the outcome per time segment.

    Args:
        c2w: (T, 4, 4) optimized camera-to-world poses.
        intrinsics: (T, 4) optimized fx, fy, cx, cy.
    """
    if not (np.isfinite(c2w).all() and np.isfinite(intrinsics).all()):
        logger.info("Fallback check: the bundle adjustment returned non-finite cameras")
        return False
    zoom = _zoom(prior.intrinsics)
    focal = np.median(np.sqrt(intrinsics[:, 0] * intrinsics[:, 1]))
    prior_focal = np.median(np.sqrt(prior.intrinsics[:, 0] * prior.intrinsics[:, 1]))
    focal_log_ratio = float(abs(np.log(focal / prior_focal)))
    logger.info(
        f"Fallback check: zoom {zoom:.3f} (max {MAX_ZOOM}), focal log-ratio {focal_log_ratio:.3f} "
        f"(max {MAX_FOCAL_LOG_RATIO})"
    )
    if zoom > MAX_ZOOM or focal_log_ratio > MAX_FOCAL_LOG_RATIO:
        return False

    edges = _segment_edges(len(c2w))
    residuals = _transfer_residuals(prior, c2w, intrinsics)
    disagreement = _translation_disagreement(c2w, prior.c2w)
    passed = True
    for start, end in zip(edges[:-1], edges[1:]):
        n_tracks, transfer_ratio, translation = 0, float("nan"), float("nan")
        if residuals is not None:
            ours, theirs = residuals[0][start:end], residuals[1][start:end]
            finite = np.isfinite(ours)
            n_tracks = int(finite.any(0).sum())
            if n_tracks >= MIN_TRACKS:
                transfer_ratio = float(np.median(ours[finite]) / max(np.median(theirs[finite]), 1e-9))
        if disagreement is not None:
            middle, values = disagreement
            inside = (middle >= start) & (middle < end) & np.isfinite(values)
            if inside.any():
                translation = float(np.median(values[inside]))
        failed = transfer_ratio > MAX_TRANSFER_RATIO or translation > MAX_TRANSLATION_DISAGREEMENT
        passed &= not failed
        status = "failed" if failed else "ok" if n_tracks >= MIN_TRACKS else "not checked by tracks"
        logger.info(
            f"  frames [{start}, {end}): {n_tracks} static tracks, transfer ratio {transfer_ratio:.2f} "
            f"(max {MAX_TRANSFER_RATIO}), translation disagreement {translation:.2f} "
            f"(max {MAX_TRANSLATION_DISAGREEMENT}) -> {status}"
        )
    return passed


def depth_scale(prior: Prior, slam_output: SLAMOutput, intrinsics: torch.Tensor) -> float:
    """Median over frames of the ratio between the SLAM map's depth and the prior's depth on static pixels."""
    slam_map = slam_output.slam_map
    if slam_map is None or not slam_map.dense_disp_frame_inds:
        return 1.0
    keyframes = np.asarray(slam_map.dense_disp_frame_inds)
    trajectory = slam_output.get_view_trajectory(0)
    fx, fy, cx, cy = intrinsics[:4].tolist()
    height, width = prior.depth.shape[1:]
    ratios = np.ones(len(prior.depth))
    for frame_idx in range(len(prior.depth)):
        xyz, _ = slam_map.get_dense_disp_pcd(int(np.argmin(np.abs(keyframes - frame_idx))), 0)
        if len(xyz) == 0:
            continue
        xyz = xyz[:: max(1, len(xyz) // 10000)]
        w2c = trajectory[frame_idx].inv().matrix().to(xyz.device)
        local = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = local[:, 2]
        x = torch.round(fx * local[:, 0] / z + cx).long()
        y = torch.round(fy * local[:, 1] / z + cy).long()
        valid = torch.isfinite(local).all(-1) & (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y, z = x[valid].cpu(), y[valid].cpu(), z[valid].cpu()
        static = prior.valid[frame_idx] & (prior.dynamic[frame_idx] < DYNAMIC_THRESHOLD)
        static = torch.from_numpy(static)[y, x]
        ratio = z[static] / torch.from_numpy(prior.depth[frame_idx])[y, x][static]
        ratio = ratio[torch.isfinite(ratio) & (ratio > 0)]
        if ratio.numel() >= 32:
            ratios[frame_idx] = float(ratio.median())
    return float(np.median(ratios))


class DownscaleProcessor(StreamProcessor):
    """Downscale frames whose longer side exceeds max_side pixels."""

    def __init__(self, max_side: int) -> None:
        super().__init__()
        self.max_side = max_side

    def update_frame_size(self, previous_frame_size: tuple[int, int]) -> tuple[int, int]:
        height, width = previous_frame_size
        scale = min(1.0, self.max_side / max(height, width))
        return round(height * scale), round(width * scale)

    def __call__(self, frame_idx: int, frame: VideoFrame) -> VideoFrame:
        size = self.update_frame_size(frame.size())
        return frame if size == frame.size() else frame.resize(size)


class PriorProcessor(StreamProcessor):
    """Assign a 4D prior's depth, static mask and shared intrinsics to the frames fed to SLAM."""

    def __init__(self, prior: Prior, intrinsics: np.ndarray) -> None:
        super().__init__()
        self.prior = prior
        self.intrinsics = intrinsics

    def update_attributes(self, previous_attributes: set[FrameAttribute]) -> set[FrameAttribute]:
        return previous_attributes | {
            FrameAttribute.METRIC_DEPTH,
            FrameAttribute.MASK,
            FrameAttribute.INSTANCE,
            FrameAttribute.INTRINSICS,
            FrameAttribute.CAMERA_TYPE,
        }

    def __call__(self, frame_idx: int, frame: VideoFrame) -> VideoFrame:
        depth, dynamic = self.prior.depth[frame_idx], self.prior.dynamic[frame_idx]
        if depth.shape != frame.size():
            raise ValueError("The prior and the video stream must share one raster")
        moving = dynamic >= DYNAMIC_THRESHOLD
        frame.metric_depth = torch.from_numpy(np.where(self.prior.valid[frame_idx], depth, 0)).to(frame.device)
        frame.mask = torch.from_numpy(np.isfinite(dynamic) & ~moving).to(frame.device)
        frame.instance = torch.from_numpy(moving.astype(np.uint8)).to(frame.device)
        frame.instance_phrases = {1: "moving object"}
        frame.intrinsics = torch.from_numpy(self.intrinsics.copy()).to(frame.device)
        frame.camera_type = CameraType.PINHOLE
        return frame


class ViPE4DPipeline(Pipeline):
    def __init__(self, prior: DictConfig, slam: DictConfig, fallback: bool, tracks: bool, output: DictConfig) -> None:
        super().__init__()
        self.prior_cfg = prior
        self.slam_cfg = slam
        self.fallback = fallback
        self.tracks = tracks
        self.out_cfg = output
        self.out_path = Path(self.out_cfg.path)
        self.out_path.mkdir(exist_ok=True, parents=True)

    def should_filter(self, stream_name: str) -> bool:
        return self.out_cfg.skip_exists and io.ArtifactPath(self.out_path, stream_name).pose_path.is_file()

    def run(self, video_data: VideoStream | MultiviewVideoList) -> AnnotationPipelineOutput:
        if isinstance(video_data, MultiviewVideoList):
            raise NotImplementedError("the ViPE4D pipeline processes one monocular video")
        artifact_path = io.ArtifactPath(self.out_path, video_data.name())
        annotate_output = AnnotationPipelineOutput()
        if self.should_filter(video_data.name()):
            logger.info(f"{video_data.name()} has been processed already, skip it")
            return annotate_output

        video_stream = ProcessedVideoStream(video_data, [DownscaleProcessor(self.prior_cfg.image_size)])
        cache_dir = Path(self.prior_cfg.cache_dir or self.out_path / self.prior_cfg.model)
        prior = make_prior(self.prior_cfg.model)(video_stream, self.prior_cfg, cache_dir)

        # The prior's pixel centers are at integer coordinates, those of the SLAM rasters at half-integers.
        slam_intrinsics = prior.shared_intrinsics()
        slam_intrinsics[2:] += 0.5
        slam_stream = ProcessedVideoStream(video_stream, [PriorProcessor(prior, slam_intrinsics)]).cache(
            "process", online=True
        )
        slam_pipeline = SLAMSystem(device=torch.device("cuda"), config=self.slam_cfg, model_cache=self.model_cache)
        slam_output = slam_pipeline.run(
            [slam_stream],
            camera_type=CameraType.PINHOLE,
            prior_poses=se3_matrix_to_se3(torch.from_numpy(prior.c2w).float(), unbatch=False),
        )
        if self.return_payload:
            annotate_output.payload = slam_output
            return annotate_output

        shared_intrinsics = slam_output.intrinsics[0].clone().cpu()
        shared_intrinsics[2:4] -= 0.5
        c2w = slam_output.get_view_trajectory(0).matrix().cpu().numpy().astype(np.float64)
        intrinsics = np.tile(shared_intrinsics[:4].numpy().astype(np.float64), (len(c2w), 1))
        if self.fallback and not check_cameras(prior, c2w, intrinsics):
            logger.info(f"{video_data.name()}: falling back to the prior's cameras")
            c2w, intrinsics = prior.c2w, prior.intrinsics
        else:
            scale = depth_scale(prior, slam_output, shared_intrinsics)
            if np.isfinite(scale) and scale > 0:
                logger.info(f"{video_data.name()}: camera translation rescaled by {1.0 / scale:.6f}")
                c2w[:, :3, 3] = c2w[0, :3, 3] + (c2w[:, :3, 3] - c2w[0, :3, 3]) / scale

        device = slam_output.intrinsics.device
        poses = se3_matrix_to_se3(torch.from_numpy(c2w).float().to(device), unbatch=False)
        output_stream = ProcessedVideoStream(
            slam_stream,
            [
                AssignAttributesProcessor(
                    {
                        FrameAttribute.POSE: poses,  # type: ignore
                        FrameAttribute.INTRINSICS: list(torch.from_numpy(intrinsics).float().to(device)),
                        FrameAttribute.METRIC_DEPTH: list(torch.from_numpy(prior.depth).to(device)),
                    }
                )
            ],
        ).cache("depth", online=True)

        artifact_path.meta_info_path.parent.mkdir(exist_ok=True, parents=True)
        if self.out_cfg.save_artifacts:
            logger.info(f"Saving artifacts to {artifact_path}")
            io.save_artifacts(artifact_path, output_stream)
            with artifact_path.meta_info_path.open("wb") as f:
                pickle.dump({"ba_residual": slam_output.ba_residual}, f)
            if self.tracks:
                tracks_3d = refine_tracks(prior, poses.matrix().cpu().numpy().astype(np.float64), intrinsics)
                io.save_track_artifacts(artifact_path, tracks_3d, prior.tracks_2d, prior.tracks_visibility)

        if self.out_cfg.save_viz:
            save_projection_video(
                artifact_path.meta_vis_path,
                output_stream,
                slam_output,
                self.out_cfg.viz_downsample,
                self.out_cfg.viz_attributes,
            )

        if self.out_cfg.save_slam_map and slam_output.slam_map is not None:
            logger.info(f"Saving SLAM map to {artifact_path.slam_map_path}")
            slam_output.slam_map.save(artifact_path.slam_map_path)

        if self.return_output_streams:
            annotate_output.output_streams = [output_stream]

        return annotate_output
