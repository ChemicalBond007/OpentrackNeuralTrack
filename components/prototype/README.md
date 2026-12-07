# Python NPU Prototype & Validator

Unpackaged x64 Python 3.12 tools for Windows ML execution-provider discovery, stock ONNX model auditing on NPU vs. CPU, and live webcam head tracking with upstream OpenTrack parity.

## Scripts

- `winml_ep_worker.py` — Queries and prepares certified Windows ML execution providers (such as `VitisAIExecutionProvider`) and manages the user-owned NTFS junction for `WindowsApps` DLLs when needed.
- `npu_validate.py` — Compiles and benchmarks the unmodified stock pose models (`models/head-pose-*.onnx`), verifies ≥ 70% Conv MAC hardware delegation via ORT assignment/profiling and VAIML manifests, and checks accuracy gates against CPU on `aflw2kmini.h5`.
- `live_npu_tracker.py` — Live webcam tracker matching upstream `tracker-neuralnet` (CPU localizer + NPU/CPU pose estimator, full-frame HUD preview, and optional OpenTrack UDP output on port 4242).
- `test_npu_validate.py` & `test_live_npu_tracker.py` — Unit tests covering junction safety, delegation/accuracy gate logic, upstream math parity, HUD rendering, and stock CPU inference on `aflw2kmini.h5`.

## Usage

Run from the repository root with the local virtual environment (`components\prototype\.venv`, backed by `tools\python312\python.exe`):

```powershell
# Inspect CLI options
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\winml_ep_worker.py --help
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\npu_validate.py --help
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\live_npu_tracker.py --help

# Prepare provider, run cold-compile validation, or run CPU live tracker
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\winml_ep_worker.py --providers VitisAIExecutionProvider
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\npu_validate.py --cold
& .\components\prototype\.venv\Scripts\python.exe .\components\prototype\live_npu_tracker.py --provider cpu
```

`live_npu_tracker.py` defaults to attempting the NPU and falling back to CPU; pass `--provider VitisAIExecutionProvider` to require the NPU strictly. Compiler logs, compiled graphs, and ORT profiles are stored in `components/prototype/.npu_cache/` (git-ignored).

## Tests

```powershell
& .\components\prototype\.venv\Scripts\python.exe -m unittest discover -s .\components\prototype -p "test_*.py" -v
```
