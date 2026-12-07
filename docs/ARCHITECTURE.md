# Architecture

This workspace extends OpenTrack's NeuralNet head tracker so pose estimation can run on a certified Windows ML NPU while keeping upstream repositories and stock ONNX models unmodified.

## Pipeline split

OpenTrack's NeuralNet tracker uses two ONNX models:

1. **Face localizer (`head-localizer.onnx`, `1x1x224x288`)** — Runs intermittently when tracking starts or when the pose ROI diverges (IoU < 0.25). Because it runs infrequently, it stays on CPU.
2. **Pose estimator (`head-pose-*.onnx`, `1x1x129x129`)** — Runs on every camera frame. This is the only model eligible for Windows ML NPU offload.

Both the native tracker and the Python prototype keep the stock ONNX files untouched (no quantization or graph rewrites). Because compiled `EPContext` graphs reset the ONNX `model_version` header to `0`, both trackers inspect the unmodified source ONNX file to determine the rotation coordinate convention (version 3 for 0.2 models, version 4 for 0.5 models).

## Delivery modes

The repository provides three ways to run or verify the tracker, plus a 3D test viewer:

1. **Integrated OpenTrack (`components/native/`)**
   Applies `opentrack-winml.patch` to the pinned upstream OpenTrack tree and builds `opentrack.exe` with the updated `opentrack-tracker-neuralnet.dll` and `opentrack-winml-compile.exe`. Users select **NeuralNet Tracker** directly inside OpenTrack with no UDP hop or Python runtime.
2. **Standalone UDP sender (`components/native/sender.cpp`)**
   Links against OpenTrack's built API/compat libraries and loads `opentrack-tracker-neuralnet.dll` and `opentrack-video-opencv.dll` to emit 48-byte little-endian `double[6]` UDP packets (`127.0.0.1:4242` by default) into an existing OpenTrack installation.
3. **Python prototype & validator (`components/prototype/`)**
   Implements algorithmic parity with upstream `tracker-neuralnet` (4:3 + multiple-of-8 crop, 4-level pyramid, localizer IoU gate, brightness normalization, pinhole intrinsics, neck offset, and OpenTrack UDP output) alongside `npu_validate.py` for hardware-delegation and accuracy auditing.
4. **FreeTrack Studio (`components/freetrack-sim/`)**
   A standalone Qt 6 / OpenGL 3.3 Windows application that reads OpenTrack's **freetrack 2.0 Enhanced** shared memory (or optional NPClient/FreeTrack client DLLs) to visualize raw vs. mapped 6DoF pose, jitter telemetry, and aim drills.

## Windows ML NPU compilation & resilience

First Start on an uncached model can take several minutes for vendor AOT compilation. To keep the tracker stable:

- **Out-of-process compilation:** Native OpenTrack launches `opentrack-winml-compile.exe` in a child process so a vendor compiler crash or hang cannot terminate OpenTrack.
- **Cache location & keying:** Compiled artifacts (`<sha256>.compiled.onnx`) are stored in `npu-cache` next to `opentrack.exe` (or `NeuralTrack-UDP.exe`) when writable. Set `OPENTRACK_NPU_CACHE_DIR` to override this location. Cache keys incorporate the source model, device selection, EP version, driver version, ORT version, and bridge mode. Do not share compiled artifacts between the Python ORT runtime and the native ORT runtime.
- **Failure cooldown:** If compilation fails, the tracker falls back to CPU and writes a `.failed` marker next to the cache entry. That entry is skipped for 24 hours across restarts unless `OPENTRACK_NPU_RETRY_COMPILE=1` is set or a cache-key input changes.
- **UI device selection:** In **NeuralNet Tracker → Tuning / Debug**, **Prepare NPU** triggers asynchronous Windows ML catalog acquisition without blocking the dialog. Device changes (**Auto (Prefer NPU)**, **CPU**, or a specific NPU) take effect on the next Start.

## VitisAI `WindowsApps` junction workaround

AMD VitisAI `2.1000.81.0` calls `GetShortPathNameW` on its execution-provider DLL inside `C:\Program Files\WindowsApps\`. For a standard Windows user, `GetShortPathNameW` can fail with `ERROR_ACCESS_DENIED (5)` and leave a truncated `C:\PROGRA~1\WindowsApps\` path, causing Peano to fail to load its VFS.

Both `components/prototype/winml_ep_worker.py` and the native tracker detect this condition and register the DLL through a user-owned NTFS directory junction (reused or retargeted when the package version changes). This requires no administrator privileges, Developer Mode, DLL copying, or edits to `WindowsApps`.

## Validation gates

`components/prototype/npu_validate.py` audits each stock pose model against a CPU reference on all 16 samples in `external/neuralnet-tracker-traincode/aflw2kmini.h5`:

- **Hardware delegation:** Verifies at least 70% of original convolution MACs execute inside a hardware partition by cross-checking ORT graph assignment, ORT profiling, and (for fused VitisAI `EPContext` nodes) the embedded VAIML hardware manifest.
- **Accuracy & numerical sanity:** Checks mean and maximum rotation error (≤ 1.5° max), `pos_size` and `box` error tolerances, output finiteness, and lower-triangularity of `rotaxis_scales_tril`.
