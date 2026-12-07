# OpenTrack NeuralTrack

Windows ML NPU acceleration for OpenTrack's NeuralNet head tracker, along with a Python validation prototype, a standalone UDP sender, and a 3D FreeTrack test viewer.

The tracker keeps face localization on CPU and offloads pose estimation to a certified Windows ML NPU when available. Existing profiles default to **Auto (Prefer NPU)**; selecting **CPU** bypasses NPU discovery and compilation on Start.

## Repository layout

| Path | Role |
| --- | --- |
| `components/native/` | Native OpenTrack Windows ML patch, build/package scripts, Windows installer, and standalone UDP sender (`NeuralTrack-UDP.exe`). |
| `components/prototype/` | Python Windows ML EP worker, hardware-delegation & accuracy validator, live webcam prototype, and unit tests. |
| `components/freetrack-sim/` | **FreeTrack Studio**, a standalone Windows OpenGL 3.3 head-tracking viewer and aim drill app for testing OpenTrack's FreeTrack 2.0 Enhanced output. |
| `docs/` | Architecture, build & packaging guide, and verification benchmarks. |

Local workspace directories (git-ignored, kept on `D:`):

- `external/` — Pinned upstream checkouts (`opentrack`, `neuralnet-tracker-traincode`).
- `models/` — Unmodified stock ONNX models copied from upstream OpenTrack.
- `deps/` — Extracted `Microsoft.Windows.AI.MachineLearning` NuGet package.
- `tools/python312/` — Local x64 Python 3.12 runtime backing `components/prototype/.venv/`.
- `dist/` — Built portable ZIPs and Windows installers (each target overwrites its own path in place).
- `.cache/` — Build trees, temporary files, and package caches.

## Quick start

### Integrated OpenTrack (recommended)

- **Windows installer:** Run `dist\OpenTrack-NeuralTrack-Setup-Windows-x64.exe` (built with `components/native/package-opentrack-installer.ps1`).
- **Portable ZIP:** Build with `.\components\native\package-opentrack.ps1`, extract `dist\OpenTrack-NeuralTrack-Windows-x64.zip`, and run `opentrack.exe`. Select **NeuralNet Tracker** as the input.

See [components/native/OPENTRACK.md](components/native/OPENTRACK.md) for usage and profile migration.

### Standalone UDP sender

Build with `.\components\native\package-sender.ps1`, extract `dist\NeuralTrack-UDP-Windows-x64.zip`, and launch `NeuralTrack-UDP.exe`. Point OpenTrack's **UDP over network** input to port **4242**.

See [components/native/SENDER.md](components/native/SENDER.md) for details.

### FreeTrack Studio

Double-click `dist\FreeTrack-Studio-Setup-Windows-x64.exe` to install, or build and test from source:

```powershell
.\components\freetrack-sim\build-and-run.ps1 -Test
.\components\freetrack-sim\build-installer.ps1
```

See [components/freetrack-sim/README.md](components/freetrack-sim/README.md).

### Python prototype & validator

```powershell
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\winml_ep_worker.py --providers VitisAIExecutionProvider
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\npu_validate.py --cold
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\live_npu_tracker.py --provider cpu
```

See [components/prototype/README.md](components/prototype/README.md).

## Documentation

- [Documentation index](docs/README.md)
- [Architecture & NPU pipeline](docs/ARCHITECTURE.md)
- [Build, test & packaging guide](docs/BUILD.md)
- [Verification & benchmarks](docs/BENCHMARKS.md)

## Summary of measured results

On the tested AMD Ryzen AI system (VitisAI `2.1000.81.0`, driver `32.0.20102.3930`), all four stock pose models compiled and ran on the NPU with 100% of source Conv MACs verified in the hardware partition. Both 0.5 models passed all accuracy gates; both 0.2 models exceeded the 1.5° maximum rotation-error limit. For `head-pose-0.5-small.onnx`, NPU execution reduced paced 60 Hz process CPU usage from 54.9% to 19.6% of one logical core, with mean inference latency moving from 2.33 ms (2 CPU threads) to 5.65 ms. Full numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
