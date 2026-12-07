# OpenTrack with NeuralTrack

Extract the full Windows x64 ZIP into its own writable folder and run `opentrack.exe`. This build replaces the original **NeuralNet Tracker** in OpenTrack; it is not a second input or a separate sender. Do not copy its DLLs into a stock OpenTrack installation, which may use different runtime libraries.

1. Set **Input** to **NeuralNet Tracker** (selected by default in the bundled profile).
2. Open the input settings with the hammer button, choose your webcam, and leave **Camera auto exposure** enabled if the camera needs to adapt to dim light. It can lower FPS in very low light. Save with **OK**.
3. Keep or choose your usual OpenTrack output and filter, then click **Start**. No UDP input, sender, or Python is needed. Camera and inference device changes apply on the next Start.

**Auto (Prefer NPU)** uses a supported Windows ML provider if available, otherwise CPU. Choose **CPU** to skip model compilation. First-time NPU compilation can take several minutes in OpenTrack.

To reuse a profile, close the portable build, copy your profile's `.ini` file into its `ini` folder (use a distinct filename), then select it from the profile list. Keep the original as a backup. If it was a UDP input profile, switch its input to **NeuralNet Tracker**. Camera, mapping, filter and output settings remain profile-specific.

With **Enable tray** on (the bundled profile enables it), clicking **X** during tracking hides OpenTrack while it continues running. Use the notification-area icon to show it again or choose **Exit**. For an imported profile, turn this on under **Options → User interface → Minimize to tray** if desired.
