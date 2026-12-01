# Agent guide

## Distribution builds

- Write each distribution build to the same output path it used before. Overwrite the old distribution in place.
- Do not create new versioned, timestamped, or suffixed distribution folders (for example `dist-2`, `build-final`, or `FreeTrack-Studio-...-v2`).
- Before writing, remove or replace only the previous output of the same build target. Leave other folders in `dist/` alone.
- If a build fails partway, rebuild into the same path. Do not leave a second copy behind.
- Mention the output path in your final report so the user knows where the build went.
