# Verification and measurements

Results here distinguish a Windows ML package being installed, an NPU device being registered with ORT, and a model actually executing on that NPU.

## Environment

- AMD Compute Accelerator is present. Windows reports driver `32.0.20102.3930`.
- `D:\msys64\ucrt64\bin\g++.exe`: GCC 16.2.0, MSYS2 Rev5.
- Microsoft.Windows.AI.MachineLearning NuGet 2.5.96, native ONNX Runtime 1.28.3.
- Python 3.12.10, Windows App SDK Python projections 2.3.0, and `onnxruntime-windowsml` 1.25.2.202605110140 are installed in the workspace. Do not share compiled artifacts between the Python and native ORT versions.
- The Python payload and venv are on `D:`. The Python installer still wrote about 11.3 MiB to its standard per-user Windows package cache on `C:` and registered Python with Windows. No Visual Studio was installed. The existing Windows App SDK runtime was sufficient.
- A UCRT64 GCC probe linked the two native NuGet DLLs directly and loaded them side by side without Visual Studio. Catalog create and enumeration returned `S_OK`. On the first probe, the catalog reported `VitisAIExecutionProvider` as certified but `NotPresent`, despite Windows listing an older AMD VitisAI framework MSIX. That probe did not register an NPU or run an NPU inference.
- The catalog's async prepare call returned `S_OK`, reached 100%, and reported `Ready`. Windows installed AMD VitisAI framework `2.1000.81.0` through its OS-managed AppX store. ORT 1.28.3 registered `VitisAIExecutionProvider` with `NPU` type, vendor `0x1022`, device `0x17f0`.
- SHA-256 comparisons verified that all five workspace ONNX files match their upstream copies. The upstream model directory is unchanged.

## Phase 1: Python validation

The Python catalog worker resolved `VitisAIExecutionProvider` as certified and `Ready`, version `2.1000.81.0`, with `--no-download`. The initial state in a fresh process was `NotReady`.

The standalone native probe also tested the stock `head-pose-0.5-small.onnx`. The VitisAI compiler in framework `2.1000.81.0` reported `[peano-lib] error: Failed to load VFS from C:\PROGRA~1\WindowsApps\` and `aiecompiler 77-23484` compiling `pm_reload_analysis0.cc`. The process did not return from `Ort::CompileModel`. Earlier `Invalid NodeIndex` messages do not identify a specific unsupported ONNX operator. An [AMD issue for an older VitisAI release](https://github.com/amd/RyzenAI-SW/issues/413) describes the same error. The stock model was not edited.

Before the fix, the Python validator saw the same VFS failure on all four stock pose models. Each attempt timed out after 240 seconds. On the original AMD DLL path, `GetShortPathNameW` returned `0` with `ERROR_ACCESS_DENIED (5)` and left `C:\PROGRA~1\WindowsApps\` in the buffer. VitisAI passed that partial string to Peano after partitioning the 0.5-small graph (`PT0`–`PT31`). This was a failure to open compiler resources, not evidence of an unsupported ONNX operator.

With the user-owned NTFS junction, the Peano command line used `vitisai-ep-link\ONNXRU~3.DLL` for `-load-vfs`. The 0.5-small compiler log reached `OpenTrack compile complete` in 190.74 s and the compiled graph contained one `EPContext`. Its cached load took 226 ms in the final validation run, excluding provider discovery and the driver fingerprint. The compiled header has `model_version = 0`; the trackers read version 4 from the unmodified source instead.

ORT assigned one context to VitisAI and 58 remaining nodes to CPU. The profile recorded one VitisAI kernel and 58 CPU kernels on a single inference. The embedded manifest identifies that context as a VAIML `hw` partition and lists the original output tensors of all 32 convolutions, accounting for 100% of source Conv MACs. The profile alone does not establish that percentage, and it does not show per-operator timings inside the fused kernel.

On all 16 `aflw2kmini.h5` samples, 0.5-small passed the numerical gates: 0.21634° mean and 1.47473° maximum rotation difference, 0.004439 maximum `pos_size` difference, and 0.006562 maximum `box` difference. All outputs were finite and the covariance factor was lower triangular.

All four stock pose models compiled and ran on VitisAI. The final validator verified 100% of source Conv MACs in the hardware partition for each model, with 63 CPU nodes for each 0.2 model and 58 for each 0.5 model. It measured the tiled weight and output shapes on an in-memory CPU copy for the 0.2 models because static ONNX shape inference does not resolve the tiling. Both 0.2 models exceeded the 1.5° maximum rotation-error gate, so the validator exited 1. All models passed the position/box, finiteness, and triangularity checks.

| Model | Cold compile s | Warm load ms | Mean / max rotation error (°) | Max `pos_size` / `box` error | Accuracy gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.2 big | 342.19 | 429 | 0.264 / 2.132 | 0.01091 / 0.01132 | Fail |
| 0.2 small | 299.85 | 223 | 0.360 / 2.803 | 0.01163 / 0.01387 | Fail |
| 0.5 big | 306.36 | 429 | 0.274 / 0.802 | 0.00446 / 0.01131 | Pass |
| 0.5 small | 190.74 | 226 | 0.216 / 1.475 | 0.00444 / 0.00656 | Pass |

Final warm validation on the first dataset crop: 500 calls after 20 warm-ups, then 120 calls paced at 60 Hz (100% CPU is one logical core; no camera or localizer). The NPU used less process CPU for every model but had higher mean latency than the two-thread CPU baseline in this run. Cold compile times above are from the initial artifact builds, some of which overlapped other validation. The cache directory contains per-model `*.compiler.log` files and ORT profiles.

| Model and backend | Mean ms | p50 ms | p95 ms | p99 ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.2 big, CPU 2 threads | 6.717 | 6.425 | 8.482 | 10.967 | 108.17 |
| 0.2 big, VitisAI + CPU tail | 8.191 | 8.348 | 9.548 | 10.155 | 16.46 |
| 0.2 small, CPU 2 threads | 2.662 | 2.454 | 4.114 | 4.731 | 54.94 |
| 0.2 small, VitisAI + CPU tail | 5.958 | 6.081 | 7.429 | 8.027 | 11.77 |
| 0.5 big, CPU 2 threads | 6.646 | 6.425 | 8.031 | 9.732 | 102.65 |
| 0.5 big, VitisAI + CPU tail | 8.218 | 8.427 | 9.691 | 10.116 | 14.11 |
| 0.5 small, CPU 2 threads | 2.329 | 2.181 | 3.379 | 3.973 | 54.91 |
| 0.5 small, VitisAI + CPU tail | 5.645 | 5.616 | 6.921 | 7.432 | 19.62 |

Independent ONNX inspection of the pinned models:

| Model | ONNX IR / opset | Source model version | Input |
| --- | --- | --- | --- |
| Localizer | 6 / 12 | 0 | `1x1x224x288` |
| Pose 0.2 small, big | 7 / 13 | 3 | `1x1x129x129` |
| Pose 0.5 small, big | 9 / 20 | 4 | `1x1x129x129` |

`aflw2kmini.h5` has 16 images and corresponding ROIs. Graph inspection is not an accuracy measurement.

The Python test suite passed 14 tests, including real junction creation, reuse, retargeting, and safe unlinking; negative checks for numerical errors and unprovable NPU placement; and stock CPU Localizer and PoseEstimator runs on `aflw2kmini.h5`.

The CPU webcam prototype ran at 640×480 via DirectShow: 30/30 frames tracked at 28.52 FPS, with one Localizer run and 30 PoseEstimator runs. Pose inference averaged 14.85 ms. A separate live loopback test received 9/9 packets from tracked frames. These are CPU smoke tests, not NPU comparisons.

An independent CPU-only inference baseline ran 500 calls per model and thread count with a zero tensor after 20 warm-ups. CPU percentage was measured separately over 120 calls paced at 60 Hz (`100%` represents one logical core). This run overlapped a native rebuild, so treat it as a baseline rather than a controlled performance comparison.

| Model | Threads | Mean ms | p50 ms | p95 ms | p99 ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 big | 1 | 9.903 | 9.860 | 10.190 | 10.639 | 57.21 |
| 0.2 big | 2 | 5.640 | 5.388 | 6.872 | 7.601 | 74.61 |
| 0.2 big | 4 | 3.835 | 3.906 | 4.866 | 5.201 | 80.18 |
| 0.2 small | 1 | 3.499 | 3.473 | 3.696 | 3.927 | 26.72 |
| 0.2 small | 2 | 1.986 | 1.836 | 2.821 | 3.196 | 30.67 |
| 0.2 small | 4 | 3.863 | 3.742 | 5.081 | 7.006 | 39.34 |
| 0.5 big | 1 | 10.450 | 10.173 | 11.533 | 15.613 | 64.25 |
| 0.5 big | 2 | 5.381 | 5.193 | 6.311 | 6.867 | 97.18 |
| 0.5 big | 4 | 5.739 | 5.489 | 7.659 | 10.742 | 91.91 |
| 0.5 small | 1 | 2.999 | 2.980 | 3.182 | 3.400 | 21.24 |
| 0.5 small | 2 | 1.783 | 1.628 | 2.569 | 3.007 | 33.02 |
| 0.5 small | 4 | 1.741 | 1.639 | 2.356 | 2.673 | 44.05 |

## Phase 2: Native tracker

- The tracker manager itself compiled and linked with GCC 16.2.0, Qt 6, and the two NuGet DLLs using `-Wall -Wextra -Werror`. A fresh process discovered `[NPU] VitisAIExecutionProvider (AMD)` and did not request preparation.
- Before the bridge, an isolated compiler probe on stock `head-pose-0.5-small.onnx` hit the same VFS error. The parent survived and loaded the source pose session on CPU with model version 4 after 128.95 s.
- With the bridge, the installed 0.5-small tracker produced a native `.compiled.onnx` with one `EPContext`. From an empty application cache, Start took 283.88 s, including camera open, while Python was compiling a different model. A fresh process with the final installed build reused the unchanged artifact and started in 3.93 s. The webcam stats reported `NPU (VitisAIExecutionProvider)` and 40/40 finite, nonzero pose reads after acquisition. CPU mode started in 3.66 s and also returned 40/40 finite, nonzero reads. The native manager reported tracker model version 4 when it loaded the same artifact without a prior discovery call.
- An isolated test supplied a compiler helper that exits with failure. With **Auto**, the tracker opened the camera and reported CPU fallback. The next process did not launch the helper. Changing the source model, setting `OPENTRACK_NPU_RETRY_COMPILE=1`, and aging the marker past 24 hours each caused a fresh attempt.
- The full Release build and install completed with UCRT64 GCC 16.2.0. The install contains `opentrack.exe`, the NeuralNet tracker DLL, the compiler helper, both Windows ML DLLs, and all five stock ONNX assets. A native smoke test loaded the installed tracker DLL, passed its constructor's built-in tests, and opened, changed the Device selection, and closed the settings dialog three times.
- The installed `opentrack.exe` launched. The final installed plugin also ran two CPU webcam start/stop cycles: Start took 2,322 ms and 1,436 ms, including camera open, with 30/30 and 29/30 finite pose reads. The settings dialog listed `Auto (Prefer NPU)`, `CPU`, and `[NPU] VitisAIExecutionProvider (AMD)`.
