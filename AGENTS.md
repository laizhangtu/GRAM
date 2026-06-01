# Repository Guidelines

## Project Structure & Module Organization
GRAM is a C++17 point-cloud registration library with optional Python bindings.
Core public headers live in `gram/include/gram/`; implementations live in
`gram/src/`. The demo executable entry point is `gram/src/main.cpp`. Python
bindings are defined in `bindings/bindings.cpp`, and Python benchmark/demo
helpers are under `demo_py/`. Build outputs belong under `build/` and should
not be committed.

## Build, Test, and Development Commands
Use CMake and Ninja from the repository root.

```bash
cmake --preset linux-debug-CPU
cmake --build --preset build-linux-debug-CPU --target gram_demo
```

This configures and builds the CPU-only debug demo on Linux. For a manual
equivalent:

```bash
cmake -S . -B build/linux-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DGRAM_BUILD_PYTHON=OFF -DGRAM_USE_TORCH_GPU=OFF
cmake --build build/linux-debug --target gram_demo
```

For Python bindings, enable `GRAM_BUILD_PYTHON=ON` and build `pygram`; pybind11
is required. Torch/CUDA is optional and falls back to the CPU stub when
unavailable.

## Coding Style & Naming Conventions
Use C++17 and keep code inside the `gram` namespace. Follow the existing style:
4-space indentation, K&R braces for functions and control blocks, `snake_case`
for functions and variables, `PascalCase` for structs/classes/enums, and `kName`
for constants such as `kEps`. Prefer Eigen matrix aliases from
`gram/include/gram/types.hpp` over ad hoc matrix types. Keep headers focused on
declarations and shared types; place implementation details in `gram/src/`.

## Testing Guidelines
There is no formal test suite in the current tree. Validate changes with at
least a clean CMake configure and `gram_demo` build. For algorithm changes, add
small deterministic checks where practical and exercise the Python demo scripts
in `demo_py/` with representative point-cloud data. Name future C++ tests by
module, for example `test_registration.cpp` or `test_spatial_compat.cpp`.

## Commit & Pull Request Guidelines
Recent history uses short, informal commit messages; keep new messages concise
but descriptive, for example `fix registration scale handling` or
`add CPU spatial compatibility test`. Pull requests should describe the problem,
summarize the implementation, list validation commands run, and call out
dependency or GPU/CUDA behavior changes. Include benchmark results or screenshots
only when changing demos, bindings, or performance-sensitive paths.

## Agent-Specific Instructions
Follow `/home/lzt/.codex/RTK.md`: prefix shell commands with `rtk` when working
in this repository. Do not overwrite unrelated local changes; this repository
may have an active dirty worktree.
