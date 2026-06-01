# GRAM
GRAM: Gaph-Guided Robust Registration with Multi-Scale Compatibility for Point Clouds

## Build

The project now follows a standard CMake layout:

- `CMakeLists.txt` is the primary build entry point.
- `CMakePresets.json` is optional convenience, not a hard dependency.
- Windows-generated compatibility files are emitted under the build directory instead of the source tree.

### Windows

Windows now defaults to Ninja. Start from the Visual Studio developer shell so `cl`, `rc`, `mt`, `INCLUDE`, and `LIB` are available:

```powershell
"D:/vstools/Common7/Tools/LaunchDevCmd.bat"
```

Then configure and build with Ninja:

```powershell
cmake --preset msvc-debug
cmake --build --preset build-msvc-debug --target gram_demo
```

With Python bindings:

```powershell
cmake --preset msvc-debug-python
cmake --build --preset build-msvc-debug-python --target pygram
```

If you prefer not to use presets, the equivalent commands are:

```powershell
cmake -S . -B build/windows-msvc-debug -G Ninja -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Debug -DGRAM_USE_TORCH_GPU=OFF -DGRAM_BUILD_PYTHON=OFF
cmake --build build/windows-msvc-debug --target gram_demo
```

### Linux

```bash
cmake -S . -B build/linux-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DGRAM_BUILD_PYTHON=OFF
cmake --build build/linux-debug --target gram_demo
```

### Dependencies

- Eigen3 is required.
- pybind11 is required only when `GRAM_BUILD_PYTHON=ON`.
- Torch is optional. If it is unavailable, the project falls back to the CPU stub backend.

## Python module usage

Build and install as a Python module from the repository root:

```powershell
pip install -e bindings
```

Then import as:

```python
import gram
```

If the extension is not built yet, `import gram` will raise an error message that reminds you to run `pip install -e bindings`.
