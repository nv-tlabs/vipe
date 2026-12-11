# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

from pydantic import field_validator

from vipe.config.base_schema import BaseConfigSchema, Field


class IntrinsicsPriorConfig(BaseConfigSchema):
    """Gaussian prior that keeps optimized intrinsics close to the intrinsics SLAM starts from."""

    sigma_focal: float = Field(gt=0.0, description="Standard deviation of the log focal length.")
    sigma_center: float = Field(
        gt=0.0,
        description="Standard deviation of the principal point, as a fraction of the focal length.",
    )
    energy_scale: float = Field(
        gt=0.0,
        description="Weight of the bundle-adjustment energy against the prior (inverse residual variance).",
    )


class BAConfig(BaseConfigSchema):
    """Bundle-adjustment solver and robust loss options."""

    dense_disp_alpha: float = Field(
        ge=0.0,
        description="Weight for dense-disparity regularization during bundle adjustment.",
    )
    fused: bool | Literal["auto"] = Field(
        description='Use the fused CUDA bundle-adjustment path. "auto" enables it automatically when the '
        "pipeline layout is compatible (single-view pinhole, no robust kernel, no rig-rotation optimization, "
        "no sparse tracks) and falls back to the generic solver otherwise; an explicit true forces the fused "
        "path and raises on unsupported layouts."
    )
    solver: Literal["legacy", "fused_v2"] = Field(
        default="legacy",
        description='Which fused-BA kernel implementation to use when `fused` selects the fused path. "legacy" '
        "(default) is the original host-assembled Eigen/SimplicialLLT-backed solver and is unaffected by this "
        'option. "fused_v2" is an opt-in, device-resident solver (GPU block assembly + GPU Cholesky, no host '
        "round-trips) that produces numerically equivalent results with lower latency. Every existing config "
        "defaults to legacy.",
    )
    intrinsics_damping_scale: float = Field(
        gt=0.0,
        description="Multiplier for damping applied to optimized camera intrinsics.",
    )
    intrinsics_prior: IntrinsicsPriorConfig | None = Field(
        default=None,
        description="Gaussian prior on the focal length and principal point optimized by the fused bundle "
        "adjustment, centered on the intrinsics SLAM starts from. Set to null (default) for no prior.",
    )
    robust_kernel: Literal["huber", "tukey", "gnc_tls"] | None = Field(
        description="Robust loss for dense-flow residuals. Set to null for L2 residuals."
    )
    robust_kernel_threshold: float = Field(
        gt=0.0,
        description="Robust-kernel threshold in 1/8-resolution feature-map pixels.",
    )
    gnc_mu_init: float = Field(gt=0.0, description="Initial mu value for the GNC-TLS robust-kernel schedule.")
    gnc_mu_step: float = Field(gt=0.0, description="Multiplicative mu update step for GNC-TLS.")
    gnc_mu_max: float = Field(gt=0.0, description="Maximum mu value for GNC-TLS.")
    gnc_n_mu_steps: int = Field(ge=1, description="Number of GNC-TLS continuation steps.")
    gnc_gn_iters_per_mu: int = Field(
        ge=1,
        description="Number of Gauss-Newton iterations to run for each GNC-TLS mu value.",
    )


class SparseTracksConfig(BaseConfigSchema):
    """Sparse feature-track backend used to seed or support SLAM."""

    name: Literal["dummy", "cuvslam"] = Field(
        description="Sparse-track provider. dummy disables external sparse tracks; cuvslam uses NVIDIA cuVSLAM."
    )


class SlamWindowConfig(BaseConfigSchema):
    """Sliding-window options for the long-sequence SLAM recipe (``pose_only_long``).

    Presence of this subtree (``slam.window``) selects ``LongSequenceSLAMSystem``
    instead of the standard ``SLAMSystem``: the keyframe buffer holds only a live
    window of at most ``max_keyframes`` keyframes, and GPU memory stays O(window)
    rather than O(sequence length).
    """

    max_keyframes: int = Field(ge=1, description="Maximum number of live keyframes kept in the GPU window.")
    retire_chunk: int = Field(
        ge=1, description="Number of oldest keyframes retired (moved to the CPU ledger) once the window fills."
    )
    local_ba_steps: int = Field(
        default=5, ge=1, description="Number of local bundle-adjustment steps run on a chunk right before retirement."
    )
    max_cached_frames: int = Field(
        default=2000,
        ge=1,
        description="Upper bound on the rolling raw-frame cache; forces an infill drain if exceeded, bounding host "
        "memory even when retirement rarely fires (e.g. near-static footage).",
    )
    keep_map: bool = Field(
        default=False,
        description="Retain the sparse SLAM map across retirements. Increases host memory with sequence length.",
    )

    @field_validator("retire_chunk")
    @classmethod
    def validate_retire_chunk(cls, value: int, info) -> int:
        max_keyframes = info.data.get("max_keyframes")
        if max_keyframes is not None and value >= max_keyframes:
            raise ValueError("retire_chunk must be smaller than max_keyframes")
        return value


class SLAMConfig(BaseConfigSchema):
    """DROID-style SLAM frontend, backend, map extraction, and metric-depth options."""

    buffer: int = Field(ge=1, description="Maximum number of keyframes stored in the SLAM graph buffer.")
    beta: float = Field(
        ge=0.0,
        description="Relative weighting of translation and rotation when measuring frame motion from optical flow.",
    )
    filter_thresh: float = Field(
        ge=0.0,
        description="Motion-filter threshold for accepting an incoming frame as a candidate keyframe.",
    )
    warmup: int = Field(ge=0, description="Number of accepted keyframes used before regular frontend updates begin.")
    keyframe_thresh: float = Field(
        ge=0.0,
        description="Frontend motion threshold below which the second-newest keyframe is removed.",
    )
    frontend_thresh: float = Field(ge=0.0, description="Distance threshold for adding frontend proximity edges.")
    frontend_window: int = Field(ge=1, description="Number of recent keyframes kept active in the frontend window.")
    frontend_radius: int = Field(ge=1, description="Frame-neighborhood radius forced into the frontend graph.")
    frontend_nms: int = Field(ge=1, description="Non-max suppression radius for frontend proximity edges.")
    seq_init: bool = Field(description="Initialize poses sequentially before regular graph optimization.")
    frontend_backend_iters: list[int] = Field(
        description="Accepted-keyframe counts at which the backend runs during frontend initialization."
    )
    backend_thresh: float = Field(ge=0.0, description="Distance threshold for adding backend proximity edges.")
    backend_radius: int = Field(ge=1, description="Frame-neighborhood radius forced into the backend graph.")
    backend_nms: int = Field(ge=1, description="Non-max suppression radius for backend proximity edges.")
    backend_iters: int = Field(ge=1, description="Number of backend optimization iterations.")
    init_disp: float = Field(gt=0.0, description="Initial inverse-depth value assigned to new keyframes.")
    optimize_intrinsics: bool = Field(description="Optimize camera intrinsics during bundle adjustment.")
    optimize_rig_rotation: bool = Field(description="Optimize rig rotations for multi-view inputs.")
    cross_view: bool = Field(
        description="Add cross-view reprojection factors for multi-view or panorama-derived inputs."
    )
    cross_view_idx: list[int] | None = Field(
        description="Optional cross-view index selection. Set to null to use the default neighboring-view selection."
    )
    adaptive_cross_view: bool = Field(description="Recompute cross-view pairs in the backend using current geometry.")
    infill_chunk_size: int = Field(ge=1, description="Chunk size for dense trajectory and disparity infill.")
    infill_dense_disp: bool = Field(description="Also optimize dense disparity while filling non-keyframe outputs.")
    map_filter_thresh: float = Field(
        ge=0.0,
        description="Depth-consistency threshold used when filtering SLAM-map points and extracting dense disparity.",
    )
    visualize: bool = Field(description="Stream SLAM internals to rerun for debugging.")
    keyframe_depth: str | None = Field(
        description="Metric depth model used on keyframes to recover scale. Examples include metric3d-small, "
        "unidepth-l, moge, moge2-l, and dav3. Set to null to skip keyframe metric-depth recovery."
    )
    ba: BAConfig = Field(description="Bundle-adjustment solver options.")
    sparse_tracks: SparseTracksConfig = Field(description="Sparse-track backend options.")
    window: SlamWindowConfig | None = Field(
        default=None,
        description="Sliding-window options for the long-sequence SLAM recipe. Set (non-null) to select "
        "LongSequenceSLAMSystem instead of the standard SLAMSystem; null (default) preserves standard behavior.",
    )

    @field_validator("window")
    @classmethod
    def validate_window(cls, value: SlamWindowConfig | None, info) -> SlamWindowConfig | None:
        if value is None:
            return value
        frontend_window = info.data.get("frontend_window")
        if frontend_window is not None:
            low_water = value.max_keyframes - value.retire_chunk
            min_low_water = frontend_window + 16
            if low_water < min_low_water:
                raise ValueError(
                    f"slam.window: max_keyframes - retire_chunk = {low_water} would intrude on the frontend "
                    f"optimization window; need at least frontend_window + 16 = {min_low_water}."
                )
        return value

    @field_validator("frontend_backend_iters")
    @classmethod
    def validate_frontend_backend_iters(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("frontend_backend_iters must not be empty")
        if any(item < 1 for item in value):
            raise ValueError("frontend_backend_iters must contain positive frame counts")
        return value

    @field_validator("cross_view_idx")
    @classmethod
    def validate_cross_view_idx(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and any(item < 0 for item in value):
            raise ValueError("cross_view_idx must contain non-negative view indices")
        return value

    def resolve_fused(self, *, single_view: bool, pinhole: bool) -> bool:
        """Resolve ``ba.fused`` to a concrete bool for the surrounding pipeline layout.

        A plain bool is returned unchanged. ``"auto"`` enables the fused CUDA path only
        when the layout satisfies every fused-kernel constraint that is knowable from
        configuration: a single-view, pinhole, identity-rig graph optimized with an L2
        (no robust kernel) loss, a fixed rig, and no sparse-track factors. Otherwise the
        generic solver is selected. The pipeline supplies ``single_view`` / ``pinhole``
        because the view count and camera model live outside the SLAM config.
        """
        fused = self.ba.fused
        if not isinstance(fused, bool):
            fused = (
                single_view
                and pinhole
                and self.ba.robust_kernel is None
                and not self.optimize_rig_rotation
                and self.sparse_tracks.name == "dummy"
            )
        if self.ba.intrinsics_prior is not None and not fused:
            raise ValueError("slam.ba.intrinsics_prior requires the fused bundle adjustment.")
        return fused
