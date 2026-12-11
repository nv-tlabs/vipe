# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-disk handoff between ViPE and an isolated Pi4 environment."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Pi4Config:
    image_size: int = 512
    query_stride: int = 16

    def __post_init__(self):
        if self.image_size < 16 or self.query_stride < 1:
            raise ValueError("image_size >= 16 and query_stride >= 1 are required")


class Pi4Cache:
    """Completed Pi4 outputs of one video: per-frame geometry and the tracks of the first-frame grid."""

    def __init__(self, cache_dir):
        self.path = Path(cache_dir).resolve()
        with (self.path / "manifest.json").open() as stream:
            self.manifest = json.load(stream)
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported Pi4 cache schema; regenerate the cache")
        if self.manifest.get("status") != "complete":
            raise ValueError("Pi4 cache inference did not finish")

    def __len__(self):
        return len(self.manifest["frames"])

    def _load(self, name):
        with np.load(self.path / name, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def frame(self, index):
        return self._load(self.manifest["frames"][index])

    def tracks(self):
        return self._load(self.manifest["tracks"])

    def valid_files(self):
        return all((self.path / name).is_file() for name in [*self.manifest["frames"], self.manifest["tracks"]])


def _json_dump(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _file_identity(path):
    location = Path(path).expanduser()
    if location.is_dir():
        location = location / "model.safetensors"
    if location.is_file():
        stat = location.stat()
        return {"path": str(location.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"model_id": str(path)}


def _source_identity(pi4_root):
    if not pi4_root:
        return None
    root = Path(pi4_root).resolve()
    digest = hashlib.sha256()
    for path in sorted((root / "pi4").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return {"path": str(root), "python_source_sha256": digest.hexdigest()}


def prepare_pi4_cache(frames, cache_dir, config=None, *, python_executable=None, pi4_root=None, weights=None):
    """Prepare or reuse the cache of one video; inference always runs in a separate Python process.

    ``frames`` yields H,W,3 uint8 RGB arrays. A cache hit requires identical RGB contents, configuration,
    model source and checkpoint identity. A changed request is written to a new generation and published
    as manifest.json once complete. Concurrent callers are serialized with a POSIX file lock.
    """
    config = config or Pi4Config()
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    executable = str(python_executable or sys.executable)
    weights = str(weights or "yyfz233/Pi4")
    with (root / ".prepare.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        input_root = root / "inputs"
        input_root.mkdir(exist_ok=True)
        sources, shape = [], None
        for rgb in frames:
            rgb = np.ascontiguousarray(rgb)
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError("Pi4 inputs must be H,W,3 uint8 RGB arrays")
            if shape is None:
                shape = rgb.shape
            if rgb.shape != shape:
                raise ValueError("All Pi4 frames must have the same raster size")
            digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            destination = input_root / f"{digest}.npy"
            if not destination.exists():
                temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, rgb, allow_pickle=False)
                temporary.replace(destination)
            sources.append(str(destination.relative_to(root)))
        if len(sources) < 2:
            raise ValueError("Pi4 requires at least two frames")
        adapter_digest = hashlib.sha256()
        for adapter_path in sorted(Path(__file__).parent.glob("*.py")):
            adapter_digest.update(adapter_path.name.encode())
            adapter_digest.update(adapter_path.read_bytes())
        request = {
            "adapter_sha256": adapter_digest.hexdigest(),
            "schema_version": SCHEMA_VERSION,
            "config": asdict(config),
            "sources": sources,
            "input_shape": list(shape),
            "weights": weights,
            "weight_identity": _file_identity(weights),
            "model_source": _source_identity(pi4_root),
        }
        fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        request["fingerprint"] = fingerprint
        try:
            cache = Pi4Cache(root)
            if cache.manifest["fingerprint"] == fingerprint and cache.valid_files():
                return cache
        except (FileNotFoundError, ValueError, KeyError):
            pass
        generation = root / "runs" / fingerprint
        generation.mkdir(parents=True, exist_ok=True)
        request["cache_dir"] = str(root)
        request["generation"] = str(generation.relative_to(root))
        request_path = generation / "request.json"
        _json_dump(request_path, request)
        environment = os.environ.copy()
        if pi4_root is not None:
            environment["PYTHONPATH"] = str(Path(pi4_root).resolve()) + os.pathsep + environment.get("PYTHONPATH", "")
        worker = Path(__file__).with_name("worker.py")
        subprocess.run([executable, str(worker), "--request", str(request_path)], env=environment, check=True)
        cache = Pi4Cache(root)
        if cache.manifest["fingerprint"] != fingerprint or not cache.valid_files():
            raise RuntimeError("Pi4 worker did not publish the requested complete cache")
        return cache
