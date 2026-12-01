# OpenTrack Windows ML NPU tracker

This workspace keeps the Python prototype and native OpenTrack changes separate from the upstream repositories and stock ONNX files. The native tracker leaves face localization on CPU and tries a certified NPU only for pose estimation. Existing profiles default to **Auto (Prefer NPU)**; **CPU** bypasses NPU discovery on Start.

## Upstream inputs

- OpenTrack: `opentrack/opentrack` at `d01c3a2ea356ddde44b100014b7cc4df36b856df` in `external/opentrack`.
- Training reference: `opentrack/neuralnet-tracker-traincode` at `06d7be1622e950aa8781c9d26be1b17f97861732` in `external/neuralnet-tracker-traincode`. Its `aflw2kmini.h5` is read-only benchmark data.
- Stock assets: copy `external/opentrack/tracker-neuralnet/models/*.onnx` to `models/`. Do not quantize or replace them.
- Native dependency: [Microsoft.Windows.AI.MachineLearning 2.5.96](https://www.nuget.org/packages/Microsoft.Windows.AI.MachineLearning/2.5.96) extracted to `deps/winml` (the versioned folder name also works).

Keep downloads, Python 3.12, the venv, and build output in this workspace on `D:`. Set `TEMP` and `TMP` to `.cache/tmp` and `PIP_CACHE_DIR` to `.cache/pip` for setup and runs. Windows manages its own App SDK and certified EP MSIX registrations.

## FreeTrack simulator

For a separate Windows viewer that tests OpenTrack's FreeTrack output in a 3D scene, see the [FreeTrack simulator](freetrack-sim/README.md).

## Prototype

Use unpackaged x64 Python 3.12 and create `prototype/.venv`. Install `wasdk-Microsoft.Windows.AI.MachineLearning[all]`, `wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap`, `onnxruntime-windowsml`, `opencv-python`, `numpy`, `scipy`, `onnx`, and `h5py` there. The Python Windows ML projection needs the matching Windows App SDK Runtime.

```powershell
& .\prototype\.venv\Scripts\python.exe .\prototype\winml_ep_worker.py --help
& .\prototype\.venv\Scripts\python.exe .\prototype\npu_validate.py --help
& .\prototype\.venv\Scripts\python.exe .\prototype\live_npu_tracker.py --help
```

To collect cold-compile results and keep a separate CPU reference:

```powershell
& .\prototype\.venv\Scripts\python.exe .\prototype\winml_ep_worker.py --providers VitisAIExecutionProvider
& .\prototype\.venv\Scripts\python.exe .\prototype\npu_validate.py --cold
& .\prototype\.venv\Scripts\python.exe .\prototype\live_npu_tracker.py --provider cpu
```

The validator returns a nonzero exit code if it cannot verify at least 70% of original convolution MACs in a hardware partition or meet any accuracy gate. It checks ORT assignment and profiling against the compiled graph and, for fused VitisAI graphs, the embedded hardware partition manifest. It leaves compiler logs and ORT profiles in `prototype/.npu_cache`. The live prototype defaults to attempting the NPU and falling back to CPU; `--provider VitisAIExecutionProvider` requests the NPU strictly.

VitisAI `2.1000.81.0` can pass a truncated `WindowsApps` path to Peano when a standard Windows user cannot resolve its DLL's short path. The prototype and native tracker register the DLL through a user-owned NTFS junction when needed. The junction is reused or updated when the package path changes. No administrator privileges, Developer Mode, DLL copies, `WindowsApps` changes, or edits to the stock models are needed.

## Native build

For a standalone sender, run `.\native\package-sender.ps1` and extract `dist\NeuralTrack-UDP-Windows-x64.zip`. Launch `NeuralTrack-UDP.exe`, choose your camera and compute device in **Tracker settings**, then click **Start**. The sender does not require Python or an OpenTrack installation. To receive and filter the poses in OpenTrack, select **UDP over network**, port **4242**, and use your existing Accela profile. See the [sender guide](native/SENDER.md).

Install the UCRT64 builds of CMake, Ninja, Qt 6 Base, Qt 6 Tools, Qt 6 Declarative, and OpenCV into the existing MSYS2 tree. Qt 6 Declarative supplies `Qt6Qml.dll` for the Qt translation tools. The build script compiles the existing translation files without updating their sources. With the pinned OpenTrack checkout and NuGet package in place:

```powershell
.\native\build-opentrack.ps1
$env:PATH = "D:\msys64\ucrt64\bin;$env:PATH"
& .\external\opentrack\build\install\opentrack.exe
```

In **NeuralNet Tracker → Tuning / Debug**, use **Prepare NPU** if the catalog needs to acquire a certified provider. Preparation does not block the dialog. Device selection applies on the next Start. The status line reports the pose backend; the localizer remains on CPU. Compiled models are stored in `npu-cache` next to `opentrack.exe` when writable. Set `OPENTRACK_NPU_CACHE_DIR` to override that location.

First Start on an uncached model can take several minutes. OpenTrack launches `opentrack-winml-compile.exe` for AOT compilation so a vendor compiler failure cannot terminate the tracker. If VitisAI cannot produce a usable artifact, pose estimation falls back to CPU. Failures are remembered in a `.failed` file beside the corresponding cache entry for 24 hours, including across restarts. A changed model, device selection, EP version, driver, ORT version, or bridge mode gets a new cache key. Set `OPENTRACK_NPU_RETRY_COMPILE=1` before launching OpenTrack to retry a failed compile immediately.

On the tested AMD system, all four stock pose models compiled and ran on VitisAI. Both 0.5 models passed the validator; both 0.2 models exceeded the 1.5° maximum rotation-error limit. For 0.5-small, the NPU reduced paced process CPU usage from 54.9% to 19.6% of one logical core, but increased mean inference latency from 2.33 ms (two CPU threads) to 5.65 ms. See [verification and measurements](docs/BENCHMARKS.md) for the full results.
