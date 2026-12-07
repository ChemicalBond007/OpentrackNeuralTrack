# Build, test & packaging guide

All local downloads, Python environments, build trees, and caches stay inside this workspace on `D:`. Windows manages its own Windows App SDK and certified execution-provider MSIX registrations.

## Prerequisites

### Upstream inputs

- **OpenTrack:** Clone `opentrack/opentrack` at commit `d01c3a2ea356ddde44b100014b7cc4df36b856df` into `external/opentrack`.
- **Training/benchmark dataset:** Clone `opentrack/neuralnet-tracker-traincode` at commit `06d7be1622e950aa8781c9d26be1b17f97861732` into `external/neuralnet-tracker-traincode` (`aflw2kmini.h5` is read-only benchmark data).
- **Stock ONNX models:** Copy `external/opentrack/tracker-neuralnet/models/*.onnx` into `models/` without modification.
- **Windows ML NuGet:** Extract [Microsoft.Windows.AI.MachineLearning 2.5.96](https://www.nuget.org/packages/Microsoft.Windows.AI.MachineLearning/2.5.96) into `deps/winml` (or `deps/Microsoft.Windows.AI.MachineLearning.2.5.96`).

### Native toolchain (MSYS2 UCRT64)

Install the UCRT64 packages for CMake, Ninja, GCC, Qt 6 Base, Qt 6 Tools, Qt 6 Declarative (`Qt6Qml.dll` for translation tools), and OpenCV into `D:\msys64\ucrt64` (or pass `-UcrtBin` to the scripts).

- Building the **FreeTrack Studio** installer also requires NSIS with `amd64-unicode` support (e.g. `mingw-w64-ucrt-x86_64-nsis`).
- Building the **OpenTrack NeuralTrack** installer requires AMD64 Inno Setup 7 (`ISCC.exe`).

## Native OpenTrack & UDP sender

Run commands from the repository root.

### Build and install OpenTrack locally

```powershell
.\components\native\build-opentrack.ps1
$env:PATH = "D:\msys64\ucrt64\bin;$env:PATH"
& .\external\opentrack\build\install\opentrack.exe
```

Pass `-PortableBuild` to override upstream `-march=native` with `-march=x86-64`.

### Package portable OpenTrack ZIP

```powershell
.\components\native\package-opentrack.ps1
```

Writes `dist\OpenTrack-NeuralTrack-Windows-x64.zip` (overwriting in place).

### Package OpenTrack Windows installer

```powershell
.\components\native\package-opentrack-installer.ps1 -InnoCompiler "C:\Path\To\ISCC.exe"
```

Uses `dist\OpenTrack-NeuralTrack-Windows-x64.zip` and the local `WT.ini` profile by default, and writes `dist\OpenTrack-NeuralTrack-Setup-Windows-x64.exe`. Pass `-CompiledModel <path-to-keyed.compiled.onnx>` to bundle a machine-specific NPU cache. The installer ships only `head-pose-0.5-small.onnx` plus the localizer; the full ZIP keeps all stock models.

### Package standalone UDP sender ZIP

```powershell
.\components\native\package-sender.ps1
```

Writes `dist\NeuralTrack-UDP-Windows-x64.zip` (overwriting in place).

## FreeTrack Studio

```powershell
# Build and run unit tests
.\components\freetrack-sim\build-and-run.ps1 -Test

# Optional: run interactive Qt 6 Test desktop suite
.\components\freetrack-sim\build-and-run.ps1 -DesktopTest

# Build portable folder in dist\FreeTrack-Studio-Windows-x64
.\components\freetrack-sim\package.ps1

# Build NSIS installer in dist\FreeTrack-Studio-Setup-Windows-x64.exe
.\components\freetrack-sim\build-installer.ps1
```

## Python prototype

Set cache environment variables before installing packages:

```powershell
$env:TEMP = "$PWD\.cache\tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
```

Create `components\prototype\.venv` from unpackaged x64 Python 3.12 (`tools\python312\python.exe`) and install `wasdk-Microsoft.Windows.AI.MachineLearning[all]`, `wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap`, `onnxruntime-windowsml`, `opencv-python`, `numpy`, `scipy`, `onnx`, and `h5py`.

Run the prototype unit tests:

```powershell
& .\components\prototype\.venv\Scripts\python.exe -m unittest discover -s .\components\prototype -p "test_*.py" -v
```

## Distribution output policy

Every packaging script overwrites its existing output path under `dist/` in place rather than creating versioned or timestamped copies, while leaving other targets in `dist/` untouched.
