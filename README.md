<div align="center">

# GRAM

### Graph-Guided Robust Registration with Multi-Scale Compatibility for Point Clouds

<p>
  <a href="https://doi.org/10.1016/j.measurement.2026.122288"><img src="https://img.shields.io/badge/Paper-Measurement-red.svg" alt="Paper"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-blue.svg" alt="C++17">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Backend-CPU%20%7C%20Torch%2FCUDA-orange.svg" alt="CPU and Torch CUDA">
</p>

<p>
  A C++17 library for robust point-cloud registration with optional Python bindings<br>
  and Torch/CUDA acceleration.
</p>

</div>

---

## 🌀 Overview

**GRAM** estimates a rigid **SE(3)** or similarity **Sim(3)** transformation from paired 3D correspondences. The returned transformation maps source points to destination points according to `p_dst ≈ s R p_src + t`. GRAM first constructs a spatial compatibility graph, generates transformation hypotheses from compatible cliques, and refines the best candidates through robust optimization.

The input consists of two row-aligned `N × 3` arrays: row `i` in the source array must correspond to row `i` in the destination array. GRAM estimates the registration transformation; feature extraction and correspondence generation are separate preprocessing steps.

## 📦 Installation

```bash
git clone https://github.com/laizhangtu/GRAM.git
cd GRAM
```

### Python API

Create and activate a Python environment:

```bash
conda create -n gram python=3.11 -y
conda activate gram
```

Install the native build dependencies for your platform.

Linux:

```bash
sudo apt update
sudo apt install -y build-essential libeigen3-dev
```

Windows (run from a Visual Studio Developer Command Prompt):

```powershell
conda install -c conda-forge eigen -y
```

Then build and install `pygram` from the repository root:

```bash
# Install a CUDA-enabled PyTorch build compatible with your CUDA toolkit.
pip install torch

# Install the build dependency group declared in pyproject.toml.
pip install --group build

# Build against the selected PyTorch installation.
pip install -e . --no-build-isolation

# Verify the installation.
python -c "import torch, pygram; print(torch.__version__); print(pygram.__file__)"
```

To include optional dependencies, replace `.` in the editable-install command with
`.[demo]` for the Open3D demo or `.[bench]` for benchmark scripts.

#### Linux

```bash
# CPU library
cmake --preset linux-debug-CPU
cmake --build --preset build-linux-debug-CPU --target gram_core

# Python/Torch GPU extension
cmake --preset linux-release-GPU -DGRAM_REQUIRE_TORCH_GPU=ON
cmake --build --preset build-linux-release-GPU --target pygram -j
```

#### Windows

Run from a Visual Studio Developer Command Prompt:

```powershell
# CPU library
cmake --preset msvc-debug-CPU
cmake --build --preset build-msvc-debug-CPU --target gram_core

# Python/Torch GPU extension
cmake --preset msvc-debug-GPU
cmake --build --preset build-msvc-debug-GPU --target pygram
```

## 🚀 Quick Start

The repository provides FPFH correspondence data under `demo_data/`. The following example uses the CUDA tensor interface:

```python
import numpy as np
import torch
import pygram

src = np.loadtxt("demo_data/000_fpfh_kpts_src.txt", dtype=np.float32)
dst = np.loadtxt("demo_data/000_fpfh_kpts_dst.txt", dtype=np.float32)

src = torch.from_numpy(src).cuda()
dst = torch.from_numpy(dst).cuda()

cfg = pygram.RegistrationConfig()
cfg.tau_compat = 0.012
cfg.tau_inlier = 0.1
cfg.num_pivot = 2000
cfg.use_multiscale = True
cfg.use_4clique = True
cfg.refine_mode = pygram.RefineMode.Progressive

result = pygram.enhanced_registration_tensor(src, dst, cfg)

print("Transformation:\n", result.T)
print("Scale:", result.s)
print("Inlier ratio:", result.stats.getf("inlier_ratio"))
```

For NumPy input, use the same configuration with `pygram.enhanced_registration(src, dst, cfg)`. GRAM also provides `robust_registration(...)` and `ransac_registration(...)` as baseline estimators.

Run the Open3D FPFH demo:

```bash
python demo_py/o3d_fpfh.py
```


## 🧪 Benchmarks

### 3DMatch and KITTI

Download the processed 3DMatch correspondences from [MAC++](https://github.com/zhangxy0517/MAC-PLUS-PLUS?tab=readme-ov-file#datasets). Expected folder structure:

```sh
DIR_3DMATCH_FPFH_FCGF
.
├── 3DMatch
│   ├── all_fcgf
│       ├── 7-scenes-redkitchen
│       └── ...
│   └── all_fpfh
│       ├── 7-scenes-redkitchen
│       └── ...
```

The complete 3DMatch and KITTI evaluation scripts can be implemented by following the structure of the [`demo_py` TurboReg](https://github.com/Laka-3DV/TurboReg/tree/main/demo_py). GRAM provides the corresponding data loaders in [`demo_py/datasets.py`](./demo_py/datasets.py). When adapting the TurboReg evaluation workflow, replace the `TurboRegGPU` initialization and `run_reg(...)` call with `pygram.RegistrationConfig` and `pygram.enhanced_registration(...)`, or use the CUDA tensor interface `pygram.enhanced_registration_tensor(...)`.

### WHU-TLS

Dataset download: [WHU-TLS Benchmark](https://3s.whu.edu.cn/ybs/en/benchmark.htm)

```sh
WHU-TLS
└── <scene>
    ├── 1-RawPointCloud
    │   └── *.las
    └── 3-GroundTruth
        └── <source>-<destination>
            └── transformation.txt
```

The included benchmark reads `.las` point clouds, computes FPFH correspondences with Open3D, runs GRAM, and reports registration recall, rotation error, translation error, and runtime.

Install the additional dependencies:

```bash
python -m pip install -e ".[bench]" --no-build-isolation
```

Run a short evaluation:

```bash
python demo_py/bench_whutls.py \
  --dir-dataset /path/to/WHU-TLS \
  --max-pairs 10
```

## 📈 Registration Performance (RR ↑, RE ↓, TE ↓)

<div align="center">

| Dataset | Descriptor | RR (%) | RE (°) | TE (cm) |
| --- | --- | ---: | ---: | ---: |
| 3DMatch | FPFH | 85.21 | 2.11 | 6.63 |
| 3DMatch | FCGF | 93.72 | 2.01 | 6.43 |
| 3DLoMatch | FPFH | 43.18 | 3.91 | 10.35 |
| 3DLoMatch | FCGF | 60.98 | 3.76 | 10.54 |
| KITTI | FPFH | 98.92 | 0.38 | 8.01 |
| KITTI | FCGF | 98.74 | 0.36 | 8.00 |
| WHU-TLS | FPFH | 58.33 | 0.132 | 8.034 |

</div>

## 📖 Citation

If you find this code useful for your work or use it in your project, please consider citing:

```
@article{TAN2026122288,
title = {GRAM: Graph-Guided Robust Registration with multi-scale compatibility for point clouds},
author = {Hao Tan and Zetao Lian and Jingyu Yang and Yimeng Wang},
journal = {Measurement},
pages = {122288},
doi = {https://doi.org/10.1016/j.measurement.2026.122288},
}
```

## Acknowledgements

GRAM builds upon several excellent open-source works:

* [prs-eth/OverlapPredator](https://github.com/prs-eth/OverlapPredator)
* [Laka-3DV/TurboReg](https://github.com/Laka-3DV/TurboReg)
* [zhangxy0517/3D-Registration-with-Maximal-Cliques](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques)
