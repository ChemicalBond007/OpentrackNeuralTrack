# Native OpenTrack & UDP Sender

This component contains the Windows ML NPU patch for OpenTrack, the standalone `NeuralTrack-UDP` sender, and all native build and packaging scripts.

## Contents

| File | Purpose |
| --- | --- |
| `opentrack-winml.patch` | Patch applied to pinned `external/opentrack` (`d01c3a2ea356ddde44b100014b7cc4df36b856df`) adding Windows ML NPU pose estimation, out-of-process AOT compilation (`opentrack-winml-compile.exe`), VitisAI junction bridge, and UI controls. |
| `build-opentrack.ps1` | Applies the patch if needed, configures with CMake/Ninja (UCRT64), builds, installs, and verifies required binaries and stock ONNX assets. |
| `package-opentrack.ps1` | Builds a portable integrated OpenTrack ZIP at `dist\OpenTrack-NeuralTrack-Windows-x64.zip`. |
| `package-opentrack-installer.ps1` & `opentrack-installer.iss` | Builds the Inno Setup Windows installer at `dist\OpenTrack-NeuralTrack-Setup-Windows-x64.exe`. |
| `sender.cpp`, `sender.rc`, `sender.ico`, `sender.png`, `package-sender.ps1` | Standalone Qt 6 UDP sender (`NeuralTrack-UDP.exe`) packaged to `dist\NeuralTrack-UDP-Windows-x64.zip`. |

## User guides

- [Integrated OpenTrack guide](OPENTRACK.md)
- [Standalone UDP sender guide](SENDER.md)
- [Full build & packaging instructions](../../docs/BUILD.md)
