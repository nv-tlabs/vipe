# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from vipe.pipeline.vipe4d import check_cameras
from vipe.priors import prior4d
from vipe.priors.pi4 import Pi4Cache, load_pi4_prior
from vipe.priors.pi4.worker import run_request
from vipe.priors.prior4d import Prior, make_prior
from vipe.tracks import dynamic, refine_tracks

N_FRAMES, HEIGHT, WIDTH, FOCAL, PLANE_DEPTH = 40, 96, 128, 100.0, 5.0


def _cameras(step: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    c2w = np.tile(np.eye(4), (N_FRAMES, 1, 1))
    c2w[:, 0, 3] = step * np.arange(N_FRAMES)
    intrinsics = np.tile([FOCAL, FOCAL, (WIDTH - 1) / 2, (HEIGHT - 1) / 2], (N_FRAMES, 1))
    return c2w, intrinsics


def _plane_prior(depth_noise: float = 0.0) -> tuple[Prior, np.ndarray]:
    """A static fronto-parallel plane seen by a camera translating sideways, and its true world points."""
    rng = np.random.default_rng(0)
    c2w, intrinsics = _cameras()
    u, v = np.meshgrid(np.arange(8, WIDTH, 16.0), np.arange(8, HEIGHT, 16.0))
    world = np.stack([(u - intrinsics[0, 2]) / FOCAL, (v - intrinsics[0, 3]) / FOCAL, np.ones_like(u)], -1)
    world = world.reshape(-1, 3) * PLANE_DEPTH
    local = world[None] - c2w[:, None, :3, 3]
    tracks_2d = local[..., :2] / local[..., 2:] * FOCAL + intrinsics[:, None, 2:]
    shape = tracks_2d.shape[:2]
    prior = Prior(
        depth=np.full((N_FRAMES, HEIGHT, WIDTH), PLANE_DEPTH, np.float32),
        valid=np.ones((N_FRAMES, HEIGHT, WIDTH), bool),
        dynamic=np.zeros((N_FRAMES, HEIGHT, WIDTH), np.float32),
        c2w=c2w,
        intrinsics=intrinsics,
        tracks_2d=tracks_2d.astype(np.float32),
        tracks_depth=PLANE_DEPTH * (1 + depth_noise * rng.standard_normal(shape)),
        tracks_visibility=np.ones(shape, np.float32),
        tracks_confidence=np.ones(shape, np.float32),
        tracks_dynamic=np.zeros(shape, np.float32),
    )
    return prior, world


def test_check_cameras_accepts_the_prior_and_rejects_wrong_cameras() -> None:
    prior, _ = _plane_prior()
    assert check_cameras(prior, prior.c2w, prior.intrinsics)

    wrong_focal = prior.intrinsics.copy()
    wrong_focal[:, :2] *= 2.0
    assert not check_cameras(prior, prior.c2w, wrong_focal)

    wrong_translation = prior.c2w.copy()
    wrong_translation[:, :3, 3] = wrong_translation[:, [1, 0, 2], 3]
    assert not check_cameras(prior, wrong_translation, prior.intrinsics)

    wrong_translation[0, 0, 3] = np.nan
    assert not check_cameras(prior, wrong_translation, prior.intrinsics)


def test_refine_tracks_fuses_static_points() -> None:
    prior, world = _plane_prior(depth_noise=0.03)
    in_image = (prior.tracks_2d[..., 0] >= 0).all(0)
    naive = world[:, 2] * prior.tracks_depth[0] / PLANE_DEPTH

    tracks = refine_tracks(prior, prior.c2w, prior.intrinsics)

    assert tracks.shape == (N_FRAMES, world.shape[0], 3)
    error = np.abs(tracks[:, in_image, 2] - PLANE_DEPTH)
    assert error.max() < 0.02 * PLANE_DEPTH
    assert error.mean() < 0.5 * np.abs(naive[in_image] - PLANE_DEPTH).mean()
    assert np.allclose(tracks[0, in_image], tracks[-1, in_image], atol=1e-3)


def test_refine_tracks_dynamic_side_does_not_depend_on_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    prior, _ = _plane_prior(depth_noise=0.01)
    object_depth = 3.0
    first = prior.tracks_2d[0].copy()
    on_object = (first[:, 0] >= 40) & (first[:, 0] <= 88) & (first[:, 1] >= 24) & (first[:, 1] <= 72)
    noise = 0.01 * rng.standard_normal((N_FRAMES, int(on_object.sum())))
    # An object in front of the plane that moves with the camera.
    prior.depth[:, 24:73, 40:89] = object_depth
    prior.dynamic[:, 24:73, 40:89] = 1.0
    prior.tracks_2d[:, on_object] = first[on_object]
    prior.tracks_depth[:, on_object] = object_depth * (1 + noise)
    prior.tracks_dynamic[:, on_object] = 1.0

    results = []
    for threads in (1, 4):
        monkeypatch.setattr(dynamic, "THREADS", threads)
        results.append(refine_tracks(prior, prior.c2w, prior.intrinsics))

    assert np.array_equal(results[0], results[1], equal_nan=True)
    assert np.abs(results[0][:, on_object, 2] - object_depth).max() < 0.05 * object_depth


def test_make_prior_rejects_an_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown 4D prior: 'nope'. Supported: pi4"):
        make_prior("nope")


def test_second_prior_needs_one_factory_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    def run_toy(stream: object, cfg: object, cache_dir: object) -> Prior:
        return _plane_prior(depth_noise=0.03)[0]

    known = prior4d.make_prior
    monkeypatch.setattr(prior4d, "make_prior", lambda model: run_toy if model == "toy" else known(model))

    prior = prior4d.make_prior("toy")(None, None, None)
    assert check_cameras(prior, prior.c2w, prior.intrinsics)
    tracks = refine_tracks(prior, prior.c2w, prior.intrinsics)
    in_image = (prior.tracks_2d[..., 0] >= 0).all(0)
    assert np.abs(tracks[:, in_image, 2] - PLANE_DEPTH).max() < 0.02 * PLANE_DEPTH
    with pytest.raises(ValueError, match="Unknown 4D prior"):
        prior4d.make_prior("nope")


def test_pi4_worker_cache_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n_frames, height, width = 3, 32, 48
    (tmp_path / "inputs").mkdir()
    sources = []
    for index in range(n_frames):
        np.save(tmp_path / "inputs" / f"{index}.npy", rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
        sources.append(f"inputs/{index}.npy")
    request = {
        "config": {"image_size": 48, "query_stride": 16},
        "sources": sources,
        "input_shape": [height, width, 3],
        "weights": "fake",
        "fingerprint": hashlib.sha256(b"fake").hexdigest(),
        "cache_dir": str(tmp_path),
        "generation": "runs/fake",
    }

    def predictor(frames: np.ndarray) -> dict[str, np.ndarray]:
        v, u = np.indices((height, width), dtype=np.float32)
        rays = np.stack([(u - 23.5) / 40.0, (v - 15.5) / 40.0, np.ones_like(u)], -1)
        points = np.broadcast_to(rays * 2.0, (1, n_frames, height, width, 3)).copy()
        poses = np.tile(np.eye(4, dtype=np.float32), (1, n_frames, 1, 1))
        poses[0, :, :3, :3] *= 1.001
        poses[0, :, 0, 3] = np.arange(n_frames)
        uv = np.broadcast_to(np.stack([u, v], -1), (1, n_frames, height, width, 2)).copy()
        ones = np.ones((1, n_frames, height, width), np.float32)
        return {
            "local_points": points,
            "metric_scale": np.array([1.5], np.float32),
            "camera_poses": poses,
            "confidence": ones,
            "dynamic_mask": 0 * ones,
            "tracks_2d": uv,
            "tracks_3d": points * 1.5 + poses[0, :, None, None, :3, 3] * 1.5,
            "visibility": ones,
            "tracking_confidence": ones,
        }

    run_request(request, predictor)
    prior = load_pi4_prior(Pi4Cache(tmp_path))

    assert prior.depth.shape == (n_frames, height, width)
    assert np.allclose(prior.depth, 3.0, atol=1e-5)
    assert np.allclose(prior.shared_intrinsics(), [40.0, 40.0, 23.5, 15.5], atol=1e-2)
    assert prior.tracks_2d.shape == (n_frames, 6, 2)
    assert np.allclose(prior.c2w[:, :3, :3] @ prior.c2w[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-9)
    assert np.allclose(prior.c2w[:, 0, 3], 1.5 * np.arange(n_frames), atol=1e-5)
    assert np.allclose(prior.tracks_depth, 3.0, rtol=2e-3)
    assert np.array_equal(prior.tracks_dynamic, np.zeros((n_frames, 6), np.float32))
