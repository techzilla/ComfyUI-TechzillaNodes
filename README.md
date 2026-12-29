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

## Planned modules

| Area | Scope |
| --- | --- |
| Session | Persistent generation sessions, continuation context, segment history, undo/redo and alternative takes |
| Video | Disk-backed video conversion and incremental I/O using standard ComfyUI VIDEO values |
| RelayVSR | Keyframe conditioning and streaming decode |
| Post-processing | Memory-efficient video filters |
| Frontend | Session management and preview controls |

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
