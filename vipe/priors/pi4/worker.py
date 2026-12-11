# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated Pi4 worker. Runs as a script in the Pi4 environment, without importing the ViPE package."""

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .cache import SCHEMA_VERSION, Pi4Config, _json_dump
else:
    from cache import SCHEMA_VERSION, Pi4Config, _json_dump

# Side of the raster on which the focal length is recovered from the point map.
FOCAL_RASTER = 64


def _numpy(array):
    if hasattr(array, "detach"):
        return array.detach().float().cpu().numpy()
    return np.asarray(array)


def _resize_float(array, input_hw):
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    return np.asarray(image.resize(tuple(input_hw[::-1]), Image.Resampling.BILINEAR), dtype=np.float32)


def nearest_samples(array, size=FOCAL_RASTER):
    """Samples of an H,W,... array on a size x size raster, taken as nearest-neighbor interpolation takes them."""
    rows, cols = ((np.arange(size) * (side / size)).astype(np.int64) for side in array.shape[:2])
    return array[rows][:, cols]


def pixel_transform(model_hw, input_hw):
    """Map model-raster pixels to input-raster pixels, pixel centers at integer coordinates."""
    sy, sx = np.asarray(input_hw) / np.asarray(model_hw)
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], dtype=np.float32)


def prediction_geometry(prediction, input_hw):
    """Convert Pi4 geometry to metric camera-Z depth and poses in the input raster.

    Pi4 predicts no intrinsics; each frame keeps the samples of its point map from which they are recovered.
    """
    local = prediction["local_points"]
    if len(local.shape) != 5 or local.shape[0] != 1 or local.shape[-1] != 3:
        raise ValueError("Pi4 local_points must have shape 1,T,H,W,3")
    scale = float(_numpy(prediction["metric_scale"]).reshape(-1)[0])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Pi4 returned an invalid metric_scale")
    poses = _numpy(prediction["camera_poses"])[0].astype(np.float32).copy()
    poses[:, :3, 3] *= scale
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-4):
        raise ValueError("Pi4 returned invalid camera-to-world matrices")
    frames = []
    for index in range(local.shape[1]):
        points = _numpy(local[0, index])
        confidence = _numpy(prediction["confidence"][0, index])
        dynamic = _numpy(prediction["dynamic_mask"][0, index])
        frames.append(
            {
                "depth": _resize_float(points[..., 2] * scale, input_hw),
                "confidence": _resize_float(confidence, input_hw),
                "dynamic_probability": _resize_float(dynamic, input_hw),
                "c2w": poses[index],
                "focal_points": nearest_samples(points).astype(np.float32),
                "focal_confidence": nearest_samples(confidence).astype(np.float32),
            }
        )
    return frames


def prediction_tracks(prediction, input_hw, stride):
    """Tracks of the first-frame pixel grid, sampled every ``stride`` model pixels."""
    height, width = prediction["local_points"].shape[2:4]
    transform = pixel_transform((height, width), input_hw)
    result = {}
    for key in ("tracks_2d", "tracks_3d", "visibility", "tracking_confidence"):
        values = _numpy(prediction[key][0, :, ::stride, ::stride]).astype(np.float32)
        channels = values.shape[-1:] if key in ("tracks_2d", "tracks_3d") else ()
        result[key] = values.reshape(values.shape[0], -1, *channels)
    result["tracks_2d"] = result["tracks_2d"] * np.diag(transform)[:2] + transform[:2, 2]
    return result


def run_request(request, predictor, runtime=None):
    """Run a request with ``predictor(uint8 T,H,W,3)``; also usable in tests."""
    config = Pi4Config(**request["config"])
    root = Path(request["cache_dir"])
    generation = root / request["generation"]
    generation.mkdir(parents=True, exist_ok=True)
    input_hw = tuple(request["input_shape"][:2])
    factor = config.image_size / max(input_hw)
    model_hw = tuple(max(16, round(side * factor / 16) * 16) for side in input_hw)
    started = time.monotonic()
    frames = []
    for source in request["sources"]:
        rgb = np.load(root / source, allow_pickle=False)
        frames.append(np.asarray(Image.fromarray(rgb).resize(model_hw[::-1], Image.Resampling.LANCZOS)))
    prediction = predictor(np.stack(frames))
    geometry = prediction_geometry(prediction, input_hw)
    frame_files = []
    for index, values in enumerate(geometry):
        filename = generation / f"frame_{index:06d}.npz"
        np.savez_compressed(filename, **values)
        frame_files.append(str(filename.relative_to(root)))
    tracks = prediction_tracks(prediction, input_hw, config.query_stride)
    tracks_file = generation / "tracks.npz"
    np.savez_compressed(tracks_file, **tracks)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "fingerprint": request["fingerprint"],
        "config": asdict(config),
        "frames": frame_files,
        "tracks": str(tracks_file.relative_to(root)),
        "input_shape": request["input_shape"],
        "model_shape": [*model_hw, 3],
        "weights": request["weights"],
        "runtime": runtime or {},
        "inference_and_export_seconds": time.monotonic() - started,
    }
    _json_dump(generation / "manifest.json", manifest)
    _json_dump(root / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    arguments = parser.parse_args()
    request = json.loads(arguments.request.read_text())
    import torch
    from pi4 import Pi4

    if not torch.cuda.is_available():
        raise RuntimeError("Pi4 requires a CUDA device")
    model = Pi4.from_pretrained(request["weights"]).to("cuda").eval()

    @torch.inference_mode()
    def predictor(frames):
        images = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).unsqueeze(0).to("cuda", torch.float32).div_(255)
        return model(images, query_frame=0)

    runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(torch.device("cuda")),
    }
    run_request(request, predictor, runtime)


if __name__ == "__main__":
    main()
