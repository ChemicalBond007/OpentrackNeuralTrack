# Documentation

## Guides

- [Architecture & NPU pipeline](ARCHITECTURE.md) — Hybrid CPU/NPU design, out-of-process AOT compilation, cache keying, VitisAI junction workaround, and validation gates.
- [Build, test & packaging guide](BUILD.md) — Pinned upstream inputs, MSYS2/UCRT64 toolchain setup, build scripts, installers, and test suites.
- [Verification & benchmarks](BENCHMARKS.md) — Cold-compile times, warm-load times, hardware-delegation audits, accuracy gates, and CPU vs. NPU latency/CPU measurements.

## Component guides

- [Native component overview](../components/native/README.md)
  - [Integrated OpenTrack user guide](../components/native/OPENTRACK.md)
  - [Standalone UDP sender user guide](../components/native/SENDER.md)
- [Python prototype & validator](../components/prototype/README.md)
- [FreeTrack Studio](../components/freetrack-sim/README.md)
