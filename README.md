# ComfyUI-TechzillaNodes

A custom node collection for ComfyUI, focused initially on memory-efficient video processing and persistent video generation sessions.

## Installation

From the ComfyUI directory:

```sh
git clone https://github.com/techzilla/ComfyUI-TechzillaNodes.git custom_nodes/ComfyUI-TechzillaNodes
```

Restart ComfyUI. The repository directory is the custom node package; no additional nesting, editable installation, or separate Python environment is needed. If dependencies are added later, install them using ComfyUI's own Python interpreter.

## Status

This is the initial package scaffold. It loads without adding nodes yet. The planned nodes and session workflow are not implemented.

## Planned nodes

| Node | Purpose |
| --- | --- |
| Video Session Context | Retrieve the active session's continuation frames and audio |
| Video Session Append | Append a newly generated segment to the active session |
| Video Session Output | Return the accumulated sequence as a disk-backed `VIDEO` |
| Image Batch to Disk Video | Convert an `IMAGE` batch to a disk-backed `VIDEO` |
| RelayVSR Video Conditioning | Extract source keyframes and prepare conditioning and latents |
| RelayVSR Streaming Decode | Decode RelayVSR latents with incremental source-frame reads and disk-backed output |
| Video Film Grain | Apply film grain incrementally to a video |

## Planned frontend features

- Persistent active session selection.
- New and open session actions.
- Undo, redo, and alternative takes.
- Branching segment history and video previews.

The session workflow will generate and store native-resolution segments independently of final rendering. Final rendering will consume the completed sequence, optionally run RelayVSR and film grain, and use ComfyUI's native video export.

## Development

- `__init__.py`: ComfyUI package entry point.
- `nodes/`: node registration and implementations.
- `core/`: shared video I/O, session storage and timeline logic.
- `web/`: frontend extension source.
- `workflows/`: example workflows.
- `tests/`: automated tests.

Run the scaffold smoke test from the repository root:

```sh
python -m unittest discover -s tests
```
