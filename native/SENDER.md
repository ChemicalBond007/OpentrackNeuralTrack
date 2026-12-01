# NeuralTrack UDP Sender

Extract the whole ZIP to a writable folder on Windows x64 and open `NeuralTrack-UDP.exe`. No Python or OpenTrack installation is needed to launch the sender.

1. In OpenTrack, choose **UDP over network** as the input and set its port to **4242**. You can keep **Accela** as the OpenTrack filter.
2. In the sender, open **Tracker settings** to choose a camera, resolution, FPS, pose model, or CPU/NPU mode. Select **OK** to save. Camera and compute changes take effect the next time you start.
3. Press **Start** in both applications. The sender defaults to `127.0.0.1:4242`. It sends finite poses as six little-endian doubles: X/Y/Z in cm and yaw/pitch/roll in degrees. The packet counter shows sends, not delivery acknowledgements.

The sender ships with an initial 1080p capture request. The camera and driver determine the mode actually delivered. The native tracker uses a cropped preview. The built-in NeuralNet filter starts disabled so it does not add lag alongside OpenTrack's Accela filter. You can change that under **Tracker settings**.

**Auto** tries the NPU and falls back to CPU. Select **CPU** to avoid first-run compilation. NPU support depends on your Windows ML catalog, driver, and certified vendor package. Use **Prepare NPU** in Tracker settings if needed. The first NPU start can take several minutes. The sender remains responsive and shows an animated progress bar while compiling; the compiler does not report percentage complete. Closing the window during model preparation asks for confirmation. **Yes** stops an active compiler and closes the sender without opening the camera; **No** lets the compile continue. Cancelling does not trigger the compile-failure cooldown. The vendor package is managed by Windows and is not in the ZIP.

Settings and the compiled-model cache stay next to the executable. The ZIP does not include your capture or profiles from another OpenTrack install. See `licenses/` for notices.
