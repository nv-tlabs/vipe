# ViPE: Video Pose Engine for Geometric 3D Perception

<p align="center">
  <img src="assets/teaser.gif" alt="teaser"/>
</p>

**TL;DR: ViPE is a useful open-source spatial AI tool for annotating camera poses and dense depth maps from raw videos!**

ViPE estimates camera intrinsics, camera motion, and dense near-metric depth maps from unconstrained raw videos, including pinhole, wide-angle, and 360-degree panorama footage.

<p align="center">
  <a href="https://research.nvidia.com/labs/toronto-ai/vipe"><img src="https://img.shields.io/badge/Project%20Page-76B900?logo=nvidia&logoColor=white" alt="Project Page"/></a>
  <a href="https://arxiv.org/abs/2508.10934"><img src="https://img.shields.io/badge/arXiv-2508.10934-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"/></a>
  <a href="https://pypi.org/project/nvidia-vipe/"><img src="https://img.shields.io/pypi/v/nvidia-vipe?logo=pypi&logoColor=white&label=PyPI" alt="PyPI"/></a>
  <a href="https://nv-tlabs.github.io/vipe/"><img src="https://img.shields.io/badge/Documentation-blue?logo=readthedocs&logoColor=white" alt="Documentation"/></a>
  <a href="https://nv-tlabs.github.io/vipe/dataset/"><img src="https://img.shields.io/badge/Datasets-4B8BBE?logo=databricks&logoColor=white" alt="Datasets"/></a>
  <a href="https://research.nvidia.com/labs/sil/projects/metrictrail/"><img src="https://img.shields.io/badge/MetricTrail%20Project%20Page-76B900?logo=nvidia&logoColor=white" alt="MetricTrail Project Page"/></a>
</p>

## News
- **2026/12**: 🚀🚀🚀 Released **ViPE4D** (`vipe4d` pipeline): camera poses, intrinsics, depth and point tracks from a feed-forward 4D prior and dense bundle adjustment. The prior is selected with `pipeline.prior.model`. [Pi4](https://github.com/yyfz/Pi4) (`pi4`) is now supported. We summarize the pose and tracking results here:

  **Camera pose**

  | Dataset | Method | ATE (cm) ↓ | RPEₜ (cm) ↓ | RPEᵣ (°) ↓ |
  |:--------|:-------|-----------:|------------:|-----------:|
  | Sintel | ViPE | 5.23 | 2.56 | 0.218 |
  | | Pi4 | 3.14 | 1.64 | 0.250 |
  | | ViPE4D | **2.16** | **0.95** | **0.164** |
  | Wild-SLAM MoCap | ViPE | 2.27 | 0.17 | 0.259 |
  | | Pi4 | 1.19 | 0.50 | 0.263 |
  | | ViPE4D | **0.37** | **0.15** | **0.258** |

  **3D point tracking**

  | Dataset | Method | APD ↑ | AJ ↑ | EPE (cm) ↓ |
  |:--------|:-------|------:|-----:|-----------:|
  | ADT | Pi4 | 74.59 | 66.90 | 5.72 |
  | | ViPE4D | **77.11** | **69.33** | **5.05** |
  | PStudio | Pi4 | 63.33 | 54.85 | 11.33 |
  | | ViPE4D | **65.26** | **56.75** | **8.80** |

- **2026/11**: Add support to run [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) for both ViPE and ViPE-Long. The inference speed is around 16 FPS for Depth Pro L and 14 FPS for Depth Pro H+, compared with 12 FPS for MoGe-2. We summarize the pose results here:

  | Dataset | MoGe-2 | DepthPro2-L | DepthPro2-H+ |
  |---|---:|---:|---:|
  | KITTI Uncalibrated | 14.05  | 10.28| **10.25**| 
  | KITTI Uncalibrated + LC | 9.78 | 6.39| **6.37**| 
  | KITTI Calibrated + LC | 7.39 | 5.90 | **5.85**|
  | KITTI Stereo + LC | 3.00 | 2.63 | **2.52**|
  | Oxford Spires Uncalibrated | 1.77 | 1.54  | **1.21**|
  | Oxford Spires Calibrated | 1.71 | 1.51  | **1.16**|

- **2026/11**: 🚀🚀🚀 Released ViPE-Long: Added long-sequence pipeline (`metrictrail`) for streaming long videos reconstruction, with metric depth and local optimization as key features. Uses the MoGe v2 (`moge2-l`) keyframe-depth prior by default.
- **2026/09**: Added long-sequence SLAM (`pose_only_long`) for arbitrarily long videos, with GPU/CPU memory bounded by a sliding keyframe window instead of growing with video length. Uses the MoGe v2 (`moge2-l`) keyframe-depth prior by default.
- **2026/06**: 🚀🚀🚀 Released ViPE 1.2.0: **2.7x speed-up with no loss of accuracy**, enabled by CUDA fused kernels, model and pipeline caching, prefetching, and other optimizations.
- **2026/05**: Merged Panorama estimation pipeline & bump release version to 1.0.0.
- **2026/01**: Integration with [Depth-Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for depth estimation (use `dav3` pipeline).
- **2025/10**: Add support to run on wide-angle videos.
- **2025/09**: Add support to run [Lyra](https://github.com/nv-tlabs/lyra) pipeline.
- **2025/08**: Initial release of ViPE.

## Installation

```bash
# From PyPI
pip install nvidia-vipe

# From source (conda for CUDA/native deps, uv for the Python env)
conda env create -f envs/cu128.yml
conda activate cu128
uv sync
uv run vipe infer YOUR_VIDEO.mp4
```

See [docs/installation.md](docs/installation.md) for details (dev/docs dependency groups, etc).

## Long-Sequence Videos

For videos too long for the default pipeline's fixed-size keyframe buffer, use the `pose_only_long` pipeline: it retires old keyframes to a compact trajectory ledger as it streams, so GPU and CPU memory stay bounded (roughly constant, not growing with video length) regardless of how many frames the video has. It uses the MoGe v2 (`moge2-l`) keyframe-depth prior by default.

```bash
# Single video
uv run vipe infer YOUR_LONG_VIDEO.mp4 -p pose_only_long -o vipe_results/

# A folder of videos: every .mp4 in the folder is processed in turn, through a single
# loaded model instance, writing each video's trajectory to vipe_results/pose/<name>.npz
uv run vipe infer YOUR_VIDEO_FOLDER/ -p pose_only_long -o vipe_results/
```

## ViPE4D

ViPE4D now estimates camera poses, intrinsics, depth and point tracks of scenes. A feed-forward 4D prior provides depth, a dynamic mask, initial cameras and point tracks; ViPE4D then refines the cameras and the point tracks. Buiding on the 4D prior, we utilize dense bundle adjustment to optimize the pose. As for the point tracks, we refine the dynamic tracks in depth along the viewing ray with local rigidity and temporal smoothness and we fuse the static tracks into a single world point from all visible frames.

```bash
python run.py pipeline=vipe4d streams.base_path=YOUR_VIDEO.mp4 \
    pipeline.output.path=vipe_results/vipe4d
# -> vipe_results/vipe4d/{pose,intrinsics,depth,mask,track}/YOUR_VIDEO.*
```

`pose` and `intrinsics` are the bundle-adjusted cameras, with the translation on the scale of the prior's depth. `depth` and `mask` is the depth and the dynamic mask.
`track/<name>.npz` holds `tracks_3d` (frames x points x 3, world frame, NaN where the prior has no 3D point), `tracks_2d` and `visibility` for a grid of points of the first frame.

### 4D priors

The prior is selected by name with `pipeline.prior.model`. [Pi4](https://github.com/yyfz/Pi4) (`pi4`) is now the default prior:

```bash
python run.py pipeline=vipe4d streams.base_path=YOUR_VIDEO.mp4 \
    pipeline.prior.model=pi4 \
    pipeline.output.path=vipe_results/vipe4d
```

Pi4 runs in its own Python environment. Install its source and requirements separately and point ViPE to them
with the variables below or with `pipeline.prior.pi4.{root,python,weights}`:

| weight | setting | default |
| --- | --- | --- |
| Pi4 (ViPE4D) | `PI4_CHECKPOINT` | https://huggingface.co/yyfz233/Pi4 |

```bash
PI4_ROOT=/path/to/external-tools/Pi4
git clone https://github.com/yyfz/Pi4.git "$PI4_ROOT"
git -C "$PI4_ROOT" checkout --detach 32dfbea9ce6268ea17446208a804710df9475c32
export PI4_ROOT
export PI4_PYTHON=/path/to/envs/pi4/bin/python
export PI4_CHECKPOINT=/path/to/checkpoints/pi4/model.safetensors
```

The external source and weights remain subject to Pi4's [code license](https://github.com/yyfz/Pi4/blob/main/LICENSE) and [model license](https://github.com/yyfz/Pi4/blob/main/LICENSE_MODEL); neither is bundled with ViPE.

## MetricTrail

MetricTrail is a **streaming metric geometry system** that combines pretrained spatial priors with bounded local geometric optimization to recover accurate camera trajectories and dense 3D reconstruction from long videos. To use metrictrail, build MetricTrail's DPVO kernels after the installation of ViPE.
### Build

```bash
uv pip install yacs numba   # DPVO runtime requirements (not ViPE dependencies)
uv pip install xformers==0.0.33.post1  # MoGe-2's DINOv2 attention
python -m vipe.metrictrail.build       # cuda_corr, cuda_ba, lietorch_backends
python -m vipe.metrictrail.build --stereo   # also the optional stereo DPVO kernels
python -m vipe.metrictrail.build --dry-run  # print the plan only
```
Point `CUDA_HOME` at the conda environment's toolkit (`export CUDA_HOME=$CONDA_PREFIX` after
`conda activate cu128`) when the shell presets another CUDA, so all extensions use nvcc 12.8.

The sources travel with ViPE's sdist (`MANIFEST.in`) and are package data of
`vipe.metrictrail`, so the build also works from an installed (non-editable) ViPE. 

### Weights

MetricTrail weights are obtained separately, with a Hugging Face release planned under the
[NVIDIA License](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf).
Set `pipeline.slam.weights` or `VIPE_METRICTRAIL_DPVO_CHECKPOINT` to the DINO-DPVO checkpoint.

| weight | setting | default |
| --- | --- | --- |
| MoGe-2 ViT-L | ViPE's own | https://github.com/microsoft/moge |
| Depth Pro 2 | `DEPTHPRO2_CHECKPOINT_DIR` | https://huggingface.co/apple/DepthPro2 |
| DINO-DPVO | `pipeline.slam.weights` | https://huggingface.co/nvidia/metrictrail |
| DINOv3 ViT-S/16| `pipeline.slam.dinov3_weights` | https://github.com/facebookresearch/dinov3|
| DINO SALAD| External loop-candidate generation | https://github.com/serizba/salad/|

For SALAD candidates, follow the [separate installation and export instructions](docs/metrictrail_optional.md#install-salad-separately).
SALAD and its checkpoints stay in that external environment; they are not bundled with ViPE.

### Depth providers

MoGe-2 remains MetricTrail's default. Depth Pro 2 is another provider in ViPE's
shared depth registry, used by both ViPE and ViPE-Long (MetricTrail). Use the same
`pipeline=metrictrail` command and replace only the two depth-provider settings:

```bash
# Depth Pro 2 L
python run.py pipeline=metrictrail streams.base_path=YOUR_VIDEO.mp4 \
    pipeline.init.calibration.depth_model=depthpro2-l \
    pipeline.slam.keyframe_depth=depthpro2-l-stream \
    pipeline.output.path=vipe_results/depthpro2_l

# Depth Pro 2 H+
python run.py pipeline=metrictrail streams.base_path=YOUR_VIDEO.mp4 \
    pipeline.init.calibration.depth_model=depthpro2-h \
    pipeline.slam.keyframe_depth=depthpro2-h-stream \
    pipeline.output.path=vipe_results/depthpro2_h
```

H+ uses the upstream preset name `depthpro2-h`. Both variants share the same FoV checkpoint
and use `DEPTHPRO2_CHECKPOINT_DIR` below for their weights. MoGe-2 remains the default.
Calibration is stateless FP32; the `-stream` provider uses causal 16-frame depth during tracking.

Depth fusion is optional. MetricTrail keeps it **off**, while ViPE's `default` pipeline uses matching Depth Pro 2 L/H+ temporal fusion when the keyframe prior is `depthpro2-l`/`depthpro2-h`. Other priors retain their existing
defaults.  For ViPE's DROID backend, use the stateless provider: like UniDepth and MoGe-2, DROID re-estimates old keyframes when intrinsics change. A causal stream must not consume those replayed frames:

```bash
python run.py pipeline=default streams.base_path=YOUR_VIDEO.mp4 \
    pipeline.slam.keyframe_depth=depthpro2-l \
    pipeline.output.save_artifacts=true \
    pipeline.output.save_slam_map=true \
    pipeline.output.save_viz=false
```

Replace `depthpro2-l` with `depthpro2-h` for H+. To select Depth Pro 2 fusion explicitly in either pipeline, add
`pipeline.post.depth_align_model=adaptive_unidepth-l_depthpro2-l`
(or `adaptive_unidepth-l_depthpro2-h` for H+). To select the existing VDA fusion, use
`pipeline.post.depth_align_model=adaptive_unidepth-l_svda` (`_vda` for the large model).
Use `pipeline.post.depth_align_model=null` to explicitly disable it.

Install the external source and its additional dependencies separately, from the activated
ViPE environment following the official repo of [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2).
Download the depth and shared FoV checkpoints from the weights link above into one directory,
keeping their original filenames:

```bash
export DEPTHPRO2_CHECKPOINT_DIR=/path/to/checkpoints/depth-pro-2
```

The external source and weights remain subject to Apple's [code license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE) and [model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL); neither is bundled with ViPE.

### Optional loop-closure dependency

Install the pose-graph dependency in the **ViPE environment**, separately from SALAD:

```bash
python -m pip install pypose==0.6.8
# Alternatively, when installing this checkout:
python -m pip install '.[metrictrail-lc]'
```

Loop closure uses PyPose on CPU for SE(3) operations and autograd, and SciPy for
sparse linear solves. PyPose is loaded only for loop-closure optimization; local
tracking does not require it. See the [file-based loop-closure workflow](docs/metrictrail_optional.md#loop-closure).

### Quick start
**The demo video** (`assets/examples/metrictrail_demo.mp4`): the in-the-wild defaults, i.e. a
280x504 cover-crop at the video's own frame rate, RGB-only SharedK calibration, local tracking.

```bash
python run.py pipeline=metrictrail streams.base_path=assets/examples/metrictrail_demo.mp4 \
    pipeline.output.path=vipe_results/metrictrail_demo
# -> vipe_results/metrictrail_demo/{pose,intrinsics,depth}/metrictrail_demo.*  and the run record
# vipe_results/metrictrail_demo/vipe/metrictrail_demo_metrictrail.json 

# point cloud export
python -m vipe.metrictrail.pointcloud vipe_results/metrictrail_demo --name metrictrail_demo \
    --video assets/examples/metrictrail_demo.mp4 --filter strict
# -> vipe_results/metrictrail_demo/pointcloud/metrictrail_demo.ply
```

**KITTI odometry**, one sequence, uncalibrated, with loop closure (frames prepared at 280x504;
data layout and every benchmark in `configs/slam/README_metrictrail.md`):

```bash
python run.py pipeline=metrictrail slam@pipeline.slam=metrictrail_local \
    streams=frame_dir_stream streams.base_path=data/KITTI/rgb/02 \
    pipeline.init.input_raster.policy=unchanged \
    pipeline.init.calibration.allow_unstable=true \
    pipeline.output.path=vipe_results/kitti

# After exporting candidate JSON for the saved trajectory:
python -m vipe.metrictrail.optional.loop_closure vipe_results/kitti --name 02 --preset kitti \
    --candidates /path/to/02-loops.json
# vipe_results/kitti/pose/02.npz (before loop closure), vipe_results/kitti/pose_lc/02.npz (after)
```

Scoring is a separate package on the `metrictrail_eval` branch (its README lists every dataset and
how to plot the aligned trajectories, `python -m metrictrail_eval.plot`):

```bash
git worktree add ../vipe-metrictrail-eval metrictrail_eval
cd ../vipe-metrictrail-eval/metrictrail_eval
python -m metrictrail_eval.score --dataset kitti --pred-format vipe --pred <repo>/vipe_results/kitti \
    --gt-root <KITTI GT, e.g. data/KITTI/prepared_280x504> --cases 02 --allow-partial --stage LC  # --stage local: before LC
```

Refer to [MetricTrail](./docs/metrictrail.md) for detailed explanations and further usages.

## License

This project will download and install additional third-party **models and softwares**. Note that these models or softwares are not distributed by NVIDIA. Review the license terms of these models and projects before use. NVIDIA-authored source is released under the [Apache License 2.0](LICENSE). Incorporated third-party code retains its applicable terms, including Unik3D (BY-NC-SA 4.0), DPVO (MIT), and LieTorch (BSD-3-Clause). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE).
