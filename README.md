# ComfyUI-TechzillaNodes

Custom ComfyUI nodes for memory-efficient video processing and persistent video-generation sessions.

## Installation

From the ComfyUI directory:

```sh
git clone https://github.com/techzilla/ComfyUI-TechzillaNodes.git custom_nodes/ComfyUI-TechzillaNodes
```

Restart ComfyUI. If already installed, run `git pull` inside the custom-node directory and restart.

Use a recent ComfyUI build with native `VIDEO`, RelayVSR and the RelayVSR Flash VAE support. PyTorch, NumPy, PyAV and aiohttp are provided by ComfyUI; do not install a separate PyTorch build into its environment.

## Nodes

| Node | Inputs | Output / effect |
| --- | --- | --- |
| Video Session Context | Tail frames | Last image, motion frames, audio tail, continuation flags and session revision token |
| Video Session Append | `IMAGE`, session token, optional `AUDIO` | Commit the generated segment to the active session |
| Video Session Output | Active session | Native disk-backed `VIDEO` timeline |
| Image Batch to Disk Video | `IMAGE`, FPS, optional `AUDIO` | FFV1 RGB16 disk-backed `VIDEO` |
| RelayVSR Video Conditioning | RelayVSR `MODEL`, `VIDEO` | Keyframe conditioning and empty `LATENT` |
| RelayVSR Streaming Decode | Flash `VAE`, sampled `LATENT`, original `VIDEO` | Upscaled disk-backed `VIDEO` |
| Video Film Grain | `VIDEO`, strength, saturation mix, seed | Lazy `VIDEO` with seeded Gaussian grain |

Find these nodes under **Techzilla** in ComfyUI.

## Video sessions

Open the **Video Sessions** sidebar. Create or open a session once; the server remembers the selection. Queue the generation workflow to append the next segment. The active timeline is the accepted sequence; undo, redo and selecting alternative takes change the timeline without deleting any generated files. Individual takes and the accumulated timeline can be previewed as on-demand MP4s. Select a session and use **Delete session** to permanently remove its segments, alternate takes, undo history and previews. Confirm the deletion first. Exported videos are kept. If you delete the active session, no other session is selected automatically. Deletion requires an idle ComfyUI queue and no preview generation; if a file is still locked, the removed session is hidden and disk cleanup is retried on refresh.

The intended operation is two workflows:

1. **Generate:** Connect Video Session Context to the normal/continuation conditioning logic of your H3 workflow. Use its last frame and motion/audio references for continuation, and its boolean flags to select the corresponding branches. Wire the native-resolution decoded `IMAGE`, generated `AUDIO` and session token into Video Session Append. Leave boundary-frame trimming enabled when H3 anchors the new segment on the previous final frame. Do not apply RelayVSR or grain during generation.
2. **Render:** Open [Session_Render_RelayVSR.json](workflows/Session_Render_RelayVSR.json) in ComfyUI. It retrieves the same active session, optionally uses RelayVSR with a stock KSampler (one step, CFG 1) and applies final grain before native Save Video. The supplied render workflow uses matching 2× RelayVSR INT8 and Flash VAE filenames; select the corresponding installed 2× or 4× pair. Choose MP4/H.264 in the native export node.

A new session first generates without continuation references. Every successful subsequent generation adds the requested duration, subject to H3 frame-count rounding and the shared boundary-frame trim. Keep native resolution, frame rate (24 FPS) and audio layout consistent within a session.

The append node checks the captured session revision both before encoding and at commit. Changing sessions or the active branch while a generation runs causes a stale-context error rather than appending to the wrong timeline.

### Storage

Sessions are stored under `ComfyUI/output/techzilla/sessions/` (or the configured ComfyUI output directory), not inside this repository:

```text
sessions/
  active.json
  <session-id>/
    session.json
    segments/
      <take-id>.mkv
    previews/
      take-<take-id>.mp4
      timeline-<take-id>.mp4
```

Session masters are immutable FFV1 RGB16 (no chroma subsampling), with uncompressed PCM float32 audio when present. Encoding is lossless after the initial normalized float-to-16-bit RGB quantization. Preview files do not replace the masters. Removed takes remain on disk to preserve alternate branches. Intermediate outputs from Image Batch to Disk Video, RelayVSR Streaming Decode, and fallback materialization of Video Film Grain use ComfyUI's temporary directory (`temp/techzilla/`). Each intermediate is removed when its last managed VIDEO reference is released, including cached VIDEO values and native trimmed/cropped views; clearing or replacing a cache entry only frees the file if nothing else references it. Pending encodes are removed on failure. Temporarily locked files are retried on later writes and cleanup at process exit; ComfyUI handles its temp directory on startup. Session masters, previews and exported videos are not affected. Temporary VIDEO objects use normal filename strings for native ComfyUI and PyAV compatibility, with a shared ownership lease separate from the filename. Third-party nodes that retain only a filename string must keep the corresponding VIDEO object alive while they use it.

### Compatibility and limitations

- No core ComfyUI changes or custom sampler are required. The RelayVSR adapter calls the installed RelayFlash decoder's keyframe and per-frame methods, preserving the shared boundary windows.
- For existing native file videos, the reader uses ComfyUI's incremental decoder where available. It recognizes the proposed `decode_chunked()` API when present; until it lands, an internal compatibility path is used for current native file videos.
- Session rendering stores the sparse RelayVSR keyframes and latent tensor in memory; diffusion sampling of extremely long videos is not chunked. The output decoder and grain do not allocate a complete upscaled frame tensor.
- The initial H3 `IMAGE` output is still materialized. Session generation bounds that allocation by segment duration.
- Video Film Grain returns a lazy VIDEO adapter: native MP4/H.264 Save Video streams bounded batches through grain and directly into final encoding, preserving the source frame rate and audio. It uses CUDA when sufficient VRAM is available, otherwise CPU. Other export formats or consumers needing a concrete file/components use the existing lossless temporary-video fallback. Seeded grain is repeatable on the same processing device; CUDA and CPU random streams can differ. The console logs decode, grain and downstream times. Existing workflows require no edits.
- The session is single-server/global, not a multi-user project manager. Sessions are retained until explicitly deleted; long FFV1 masters and saved alternatives may consume substantial disk space.
- RGB SDR input is supported. Alpha, HDR, and mixed-rate arbitrary video lists are not supported. The initial film-grain filter and fading join-luminance correction are independent implementations, not exact Lokken replacements.
- The included tests exercise actual PyAV FFV1 and PCM I/O, timeline operations, and RelayFlash window ordering with a synthetic decoder. Full ComfyUI frontend integration and released RelayVSR CUDA checkpoint parity remain to be validated on a target installation.

## Development

- `nodes/`: ComfyUI nodes and registrations.
- `core/`: video I/O, session store, timeline, RelayFlash adapter and API routes.
- `web/`: session sidebar.
- `workflows/`: example workflows.
- `tests/`: automated tests.

From the repository root:

```sh
python -m unittest discover -s tests -v
```

PyAV/PyTorch-dependent tests are skipped if those dependencies are unavailable.
