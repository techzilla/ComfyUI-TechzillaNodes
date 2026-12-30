"""Persistent, immutable video takes and an atomic active timeline."""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid
from typing import Any

_ID = re.compile(r"[0-9a-f]{32}\Z")
_DELETING = re.compile(r"\.deleting-[0-9a-f]{32}-[0-9a-f]{32}\Z")
_LOCK = threading.RLock()


class SessionConflict(RuntimeError):
    """The session changed while a queued generation was running."""


def _id(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Invalid session or take ID")
    return value


def _new_id() -> str:
    return uuid.uuid4().hex


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (f".{path.name}.{_new_id()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _normalize_metadata(metadata: dict | None) -> dict:
    """Snapshot optional prompt metadata without allowing invalid JSON in the manifest.

    ComfyUI can put NaN and infinities in otherwise valid prompt data. Replace
    those sentinel values (and non-JSON objects) with null in the snapshot only.
    A malformed optional metadata object must not discard an encoded take.
    """
    if not metadata:
        return {}
    try:
        encoded = json.dumps(metadata, allow_nan=True, default=lambda _: None)
        return json.loads(encoded, parse_constant=lambda _: None)
    except (TypeError, ValueError, OverflowError, RecursionError):
        logging.getLogger(__name__).warning(
            "Could not serialize take metadata; retaining the video without its prompt",
            exc_info=True,
        )
        notes = metadata.get("notes", "")
        return {
            "notes": notes if isinstance(notes, str) else "",
            "prompt": None,
            "metadata_warning": "Prompt metadata could not be serialized",
        }


class SessionStore:
    """Single-server store. All manifest updates use an optimistic revision check."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, session_id: str) -> Path:
        return self.root / _id(session_id)

    def _manifest(self, session_id: str) -> Path:
        return self._dir(session_id) / "session.json"

    def load(self, session_id: str) -> dict:
        return _read_json(self._manifest(session_id))

    def active_id(self) -> str | None:
        try:
            return _id(_read_json(self.root / "active.json")["session_id"])
        except FileNotFoundError:
            return None

    def active(self, create: bool = False) -> dict | None:
        with _LOCK:
            session_id = self.active_id()
            if session_id is None:
                return self.create() if create else None
            return self.load(session_id)

    def list(self) -> list[dict]:
        with _LOCK:
            if not self.root.exists():
                return []
            result = []
            for path in self.root.iterdir():
                if not path.is_dir() or _ID.fullmatch(path.name) is None:
                    continue
                try:
                    session = self.load(path.name)
                except FileNotFoundError:
                    continue
                result.append({
                    "id": session["id"], "name": session["name"],
                    "head": session["head"], "updated_at": session["updated_at"],
                    "frame_count": sum(t["frames"] for t in self.timeline(session)),
                })
            return sorted(result, key=lambda s: s["updated_at"], reverse=True)

    def create(self, name: str = "") -> dict:
        with _LOCK:
            session_id = _new_id()
            name = name.strip()[:120] or time.strftime("Sequence %Y-%m-%d %H:%M:%S")
            now = time.time()
            session = {
                "version": 1, "id": session_id, "name": name,
                "created_at": now, "updated_at": now, "revision": 0,
                "fps": 24, "head": None, "takes": {}, "redo": [],
                "width": None, "height": None,
            }
            directory = self._dir(session_id)
            (directory / "segments").mkdir(parents=True, exist_ok=False)
            _write_json(self._manifest(session_id), session)
            _write_json(self.root / "active.json", {"session_id": session_id})
            return session

    def select(self, session_id: str) -> dict:
        with _LOCK:
            session = self.load(session_id)
            _write_json(self.root / "active.json", {"session_id": session["id"]})
            return session

    def _purge_deleted_directory(self, path: Path) -> bool:
        # Only delete quarantined directories created by this store, never a
        # symlink/junction or another file in the configured output directory.
        if (_DELETING.fullmatch(path.name) is None or path.parent != self.root
                or path.resolve() != self.root.resolve() / path.name):
            return False
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            return not path.exists()
        except OSError:
            logging.getLogger(__name__).debug("Session file cleanup deferred: %s", path, exc_info=True)
            return False
        return True

    def _retry_deleted(self) -> bool:
        if not self.root.exists():
            return True
        complete = True
        for path in self.root.iterdir():
            if _DELETING.fullmatch(path.name) is not None and path.is_dir():
                if not self._purge_deleted_directory(path):
                    complete = False
        return complete

    def delete(self, session_id: str, expected_revision: int) -> None:
        """Remove exactly the confirmed revision, retaining unrelated sessions.

        Quarantine with a same-filesystem rename before removing files so an
        interrupted or partially failed rmtree can never expose a damaged session.
        """
        with _LOCK:
            directory = self._dir(session_id)
            if directory.resolve() != self.root.resolve() / session_id:
                raise ValueError("Refusing to delete a session outside the session store")
            session = self.load(session_id)
            if type(expected_revision) is not int or session["revision"] != expected_revision:
                raise SessionConflict("Session changed since confirmation; refresh and try again.")
            active_path = self.root / "active.json"
            was_active = self.active_id() == session_id
            quarantined = self.root / f".deleting-{session_id}-{_new_id()}"
            if was_active:
                # Clear first, so even a process crash cannot leave active.json
                # pointing at a session whose directory has already been moved.
                active_path.unlink()
            try:
                directory.rename(quarantined)
            except OSError:
                if was_active:
                    _write_json(active_path, {"session_id": session_id})
                raise
            self._purge_deleted_directory(quarantined)

    @staticmethod
    def token(session: dict | None) -> str:
        if session is None:
            return "no-active-session"
        return f'{session["id"]}:{session["revision"]}:{session["head"] or "-"}'

    @staticmethod
    def timeline(session: dict, head: str | None = None, *, use_active: bool = True) -> list[dict]:
        current = session["head"] if use_active else head
        takes = []
        seen = set()
        while current is not None:
            if current in seen:
                raise ValueError("Invalid cycle in session timeline")
            seen.add(current)
            take = session["takes"][current]
            takes.append(take)
            current = take["parent"]
        return list(reversed(takes))

    def segment_path(self, session_id: str, take_id: str) -> Path:
        return self._dir(session_id) / "segments" / f"{_id(take_id)}.mkv"

    def preview_path(self, session_id: str, take_id: str, whole: bool) -> Path:
        return self._dir(session_id) / "previews" / f"{'timeline' if whole else 'take'}-{_id(take_id)}.mp4"

    def stage(self, session_id: str) -> Path:
        return self._dir(session_id) / "segments" / f".pending-{_new_id()}.mkv"

    def snapshot_for_token(self, token: str) -> dict:
        with _LOCK:
            active = self.active()
            if active is None or self.token(active) != token:
                raise SessionConflict("Active session or timeline changed; queue generation again.")
            return active

    def _save_update(self, session: dict) -> dict:
        session["revision"] += 1
        session["updated_at"] = time.time()
        _write_json(self._manifest(session["id"]), session)
        return session

    def append(self, token: str, staged_file: Path, info: dict, metadata: dict | None = None) -> tuple[dict, dict]:
        """Publish an already-complete file only if the original context is still current."""
        with _LOCK:
            session = self.snapshot_for_token(token)
            width, height, frames = (int(info[k]) for k in ("width", "height", "frames"))
            if width < 1 or height < 1 or frames < 1:
                raise ValueError("A segment must contain at least one valid frame")
            if int(info["fps"]) != session["fps"]:
                raise ValueError("Session segments must be 24 FPS")
            if session["width"] is not None and (width, height) != (session["width"], session["height"]):
                raise ValueError("Generation resolution must stay constant within a session")
            if staged_file.parent.resolve() != (self._dir(session["id"]) / "segments").resolve():
                raise ValueError("Staged file is outside the selected session")
            if not staged_file.is_file() or not staged_file.stat().st_size:
                raise ValueError("Staged segment was not written")
            take_id = _new_id()
            take = {
                "id": take_id, "parent": session["head"],
                "frames": frames, "width": width, "height": height,
                "fps": session["fps"], "created_at": time.time(),
                "audio_rate": info.get("audio_rate"), "audio_channels": info.get("audio_channels"),
                "metadata": _normalize_metadata(metadata),
            }
            # All audible takes must share a sample rate and layout. Missing audio is
            # represented by silence on read, so it never shifts the timeline.
            for existing in self.timeline(session):
                if existing.get("audio_rate") and take["audio_rate"]:
                    if (existing["audio_rate"], existing["audio_channels"]) != (take["audio_rate"], take["audio_channels"]):
                        raise ValueError("Audio sample rate and channels must stay constant within a timeline")
            destination = self.segment_path(session["id"], take_id)
            os.replace(staged_file, destination)
            try:
                session["takes"][take_id] = take
                session["head"] = take_id
                session["redo"] = []
                session["width"], session["height"] = width, height
                self._save_update(session)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
            return session, take

    def undo(self) -> dict:
        with _LOCK:
            session = self.active()
            if session is None or session["head"] is None:
                raise ValueError("No segment to undo")
            head = session["head"]
            session["redo"].append(head)
            session["head"] = session["takes"][head]["parent"]
            return self._save_update(session)

    def redo(self) -> dict:
        with _LOCK:
            session = self.active()
            if session is None or not session["redo"]:
                raise ValueError("No segment to redo")
            take_id = session["redo"][-1]
            if session["takes"][take_id]["parent"] != session["head"]:
                raise ValueError("Redo does not belong to the active branch")
            session["redo"].pop()
            session["head"] = take_id
            return self._save_update(session)

    def use_take(self, take_id: str) -> dict:
        with _LOCK:
            session = self.active()
            if session is None or _id(take_id) not in session["takes"]:
                raise ValueError("Take not found in the active session")
            if session["head"] == take_id:
                return session
            session["head"] = take_id
            session["redo"] = []
            return self._save_update(session)

    def view(self) -> dict:
        with _LOCK:
            cleanup_complete = self._retry_deleted()
            result = {"active": None, "sessions": self.list()}
            if not cleanup_complete:
                result["warning"] = "Session removed, but some files remain locked. Close previews and refresh to retry disk cleanup."
            session = self.active()
            if session is None:
                return result
            state = copy.deepcopy(session)
            for take in state["takes"].values():
                take["metadata"] = {"notes": take.get("metadata", {}).get("notes", "")}
            timeline = self.timeline(session)
            state["timeline"] = [take["id"] for take in timeline]
            state["frame_count"] = sum(take["frames"] for take in timeline)
            state["duration"] = state["frame_count"] / state["fps"]
            result["active"] = state
            return result


def get_store() -> SessionStore:
    import folder_paths

    return SessionStore(Path(folder_paths.get_output_directory()) / "techzilla" / "sessions")
