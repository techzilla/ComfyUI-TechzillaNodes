"""Local ComfyUI API for persistent sessions and on-demand video previews."""

from __future__ import annotations

import asyncio
import threading

from aiohttp import web

from .session_store import SessionConflict, get_store
from .video_io import audio_for_video, iter_frames, timeline_video, video_info, write_video

_PREVIEW_LOCK = threading.Lock()
_registered = False


def _state():
    return get_store().view()


def _delete_session(store, session_id, expected_revision):
    from server import PromptServer

    queue = PromptServer.instance.prompt_queue
    # ComfyUI 0.48.2 guards both enqueue and running-job transitions with this
    # reentrant mutex. Hold it over the check and deletion, not just the check.
    if not _PREVIEW_LOCK.acquire(blocking=False):
        raise SessionConflict("A session preview is being generated; wait and try again.")
    try:
        with queue.mutex:
            if queue.get_tasks_remaining():
                raise SessionConflict("Wait for ComfyUI's running and queued jobs to finish before deleting a session.")
            store.delete(session_id, expected_revision)
    finally:
        _PREVIEW_LOCK.release()


def _action(data):
    store = get_store()
    action = data.get("action")
    if action == "new":
        store.create(str(data.get("name", "")))
    elif action == "open":
        store.select(data["session_id"])
    elif action == "undo":
        store.undo()
    elif action == "redo":
        store.redo()
    elif action == "use_take":
        store.use_take(data["take_id"])
    elif action == "delete":
        _delete_session(store, data["session_id"], data["revision"])
    else:
        raise ValueError("Unknown session action")
    return store.view()


def _preview(session_id, take_id, whole):
    store = get_store()
    with _PREVIEW_LOCK:
        session = store.load(session_id)
        if take_id not in session["takes"]:
            raise ValueError("Unknown take")
        path = store.preview_path(session_id, take_id, whole)
        if not path.is_file():
            takes = (store.timeline(session, take_id, use_active=False) if whole
                     else [session["takes"][take_id]])
            video = timeline_video(session, store, takes)
            info = video_info(video)
            write_video(path, iter_frames(video), info, audio_for_video(video, info), preview=True)
    return path


def _error(error):
    status = 409 if isinstance(error, SessionConflict) else 404 if isinstance(error, FileNotFoundError) else 400
    return web.json_response({"error": str(error)}, status=status)


async def _get_state(request):
    try:
        return web.json_response(await asyncio.to_thread(_state))
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        return _error(error)


async def _post_action(request):
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Expected an object")
        return web.json_response(await asyncio.to_thread(_action, data))
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        return _error(error)


async def _get_preview(request):
    try:
        path = await asyncio.to_thread(
            _preview, request.match_info["session_id"], request.match_info["take_id"],
            request.query.get("timeline") == "1",
        )
        return web.FileResponse(path)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        return _error(error)


def register_routes():
    global _registered
    if _registered:
        return
    try:
        from server import PromptServer
    except ImportError:
        return
    if PromptServer.instance is None:
        return
    routes = PromptServer.instance.routes
    routes.get("/techzilla/session/state")(_get_state)
    routes.post("/techzilla/session/action")(_post_action)
    routes.get("/techzilla/session/preview/{session_id}/{take_id}")(_get_preview)
    _registered = True
