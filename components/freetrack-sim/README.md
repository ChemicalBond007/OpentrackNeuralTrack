# FreeTrack Studio

A Windows head-tracking test scene for OpenTrack's **freetrack 2.0 Enhanced** output. The scene requires OpenGL 3.3 Core.

**Double-click `dist\FreeTrack-Studio-Setup-Windows-x64.exe`** to install on an AMD64 (Intel or AMD x64) Windows PC. Then open **FreeTrack Studio** from the Start menu. No administrator access, PowerShell, or MSYS2 setup is needed. To remove the app, use **Installed apps** in Windows Settings.

## Controls

1. In OpenTrack, select **freetrack 2.0 Enhanced** as the output and start tracking.
2. Leave the simulator on **FreeTrack shared memory**. The status turns green when the output frame counter moves. This input is read-only and does not change the registered game ID. OpenTrack and the simulator must run in the same Windows session.
3. Press **C** or **F12** to recenter the simulator. This does not recenter OpenTrack or change the telemetry.
4. Press **1**, **2**, or **3** for head aim, the orbitable external head, or both. Drag the external view to orbit. The orange ghost shows raw pose when available.
5. For a test without OpenTrack, select **Mouse**. Drag in the main scene to look. Use **WASD** to move, **R/F** to move up/down, and **Q/E** to roll.

Use **Space** or click in the main scene to confirm alignment in the fixed grid or precision flick exercises. **Dwell lock** is also available for these exercises.

Select **Moving marker** to practice one of two flight-sim interactions:

- **IR:** Sweep the reticle across the marker to score an acquisition. No press or dwell is required. Hold on it and it counts only once until you leave and re-enter.
- **Lock:** Press **Space** or click once to open the **Lock window**. Any part of the marker touching or crossing the **4° × 4°** box during that window counts immediately, even if its center stays outside. If nothing overlaps before the window expires, the attempt misses. The window defaults to **500 ms** and is adjustable from **0 to 5000 ms**. At zero, only overlap at the instant you press counts.

Adjust the yaw and pitch travel, the duration of each motion cycle, and the marker diameter. Set both travel values to zero for a stationary marker. Changing the motion or diameter restarts the drill. Diameter changes overlap in both modes, but the Lock box remains 4° × 4°.

The pose table shows degrees and millimeters, plus one-second mapped-pose RMS deviation and peak-to-peak spread. Hold still to measure jitter; intentional movement also contributes. The graph shows the last five seconds, and the status rate comes from publisher frame counts, not render rate.

**Correct tracker axes** flips Pitch, X, and Z in the scene and is on by default. It leaves Yaw, Roll, and Y unchanged. Turn it off if your OpenTrack profile already compensates for those directions, or use **Invert** to adjust individual axes. The correction does not change mouse controls or telemetry.

The optional DLL modes use the registry paths set by OpenTrack and are intended to test OpenTrack's own client DLLs. Enable the corresponding interface in the OpenTrack output settings. NPClient uses profile 0, can change the current game ID, and supplies mapped data only. Use the default shared-memory mode if a game is already connected.

## Rebuild or test

Packaging uses the same MSYS2 UCRT64 CMake, Ninja, GCC and Qt 6 Base packages as the native OpenTrack build. From the repository root:

```powershell
.\components\freetrack-sim\build-installer.ps1
.\components\freetrack-sim\build-and-run.ps1 -Test
```

Building the installer also requires NSIS with `amd64-unicode` support (for example, MSYS2's `mingw-w64-ucrt-x86_64-nsis`). Pass `-UcrtBin` if MSYS2 is installed elsewhere, or `-MakeNsis` to point to a different compiler. `package.ps1` can still build a portable folder for local testing. On an interactive Windows desktop with Qt 6 Test installed, add `-DesktopTest` to check rendering, controls and reconnection against an isolated test stream. The test opens a window briefly.
