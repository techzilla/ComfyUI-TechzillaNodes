"""ComfyUI nodes for persistent continuation sessions."""

from ..core.session_store import get_store
from ..core.timeline import prepare_append, session_tail
from ..core.video_io import timeline_video, write_video


def _notify():
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("techzilla.session.changed", {})
    except Exception:
        # Notifications are optional; a committed take must stay successful.
        import logging
        logging.getLogger(__name__).debug("Session notification unavailable", exc_info=True)


class VideoSessionContext:
    CATEGORY = "Techzilla/session"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "BOOLEAN", "STRING", "INT", "BOOLEAN")
    RETURN_NAMES = ("last_frame", "motion_reference", "audio_reference", "has_previous", "session_token", "total_frames", "has_audio")
    FUNCTION = "context"
    DESCRIPTION = "Read only the continuation tail of the persistent active session; new sessions have no reference frames."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tail_frames": ("INT", {"default": 39, "min": 1, "max": 240})}}

    @classmethod
    def IS_CHANGED(cls, tail_frames):
        return get_store().token(get_store().active())

    def context(self, tail_frames):
        store = get_store()
        session = store.active(create=True)
        token = store.token(session)
        if not session["head"]:
            _notify()
            return (None, None, None, False, token, 0, False)
        frames, audio = session_tail(store, session, tail_frames)
        last = frames[-1:].clone()
        return (last, frames, audio, True, token,
                sum(t["frames"] for t in store.timeline(session)), audio is not None)


class VideoSessionAppend:
    CATEGORY = "Techzilla/session"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("take_id",)
    FUNCTION = "append"
    OUTPUT_NODE = True
    DESCRIPTION = "Commit an IMAGE segment to the exact session revision that supplied continuation context."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "session_token": ("STRING", {"forceInput": True}),
                "trim_first_frame": ("BOOLEAN", {"default": True}),
                "match_join_brightness": ("BOOLEAN", {"default": True}),
                "brightness_fade_frames": ("INT", {"default": 24, "min": 1, "max": 240}),
            },
            "optional": {"audio": ("AUDIO",), "notes": ("STRING", {"default": "", "multiline": True})},
            "hidden": {"prompt": "PROMPT"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Never cache the side effect; the revision token prevents stale or duplicate commits.
        return float("nan")

    def append(self, images, session_token, trim_first_frame, match_join_brightness,
               brightness_fade_frames, audio=None, notes="", prompt=None):
        store = get_store()
        session = store.snapshot_for_token(session_token)
        frames, info, audio = prepare_append(
            store, session, images, audio, trim_first_frame, match_join_brightness, brightness_fade_frames
        )
        stage = store.stage(session["id"])
        try:
            write_video(stage, frames, info, audio)
            updated, take = store.append(session_token, stage, {
                "width": info.width, "height": info.height, "frames": info.frames, "fps": int(info.fps),
                "audio_rate": audio["sample_rate"] if audio is not None else None,
                "audio_channels": audio["waveform"].shape[1] if audio is not None else None,
            }, {"notes": notes, "prompt": prompt})
        finally:
            stage.unlink(missing_ok=True)
        _notify()
        duration = sum(t["frames"] for t in store.timeline(updated)) / updated["fps"]
        return {"ui": {"text": [f"Appended {info.frames} frames · {duration:.2f} seconds total"]},
                "result": (take["id"],)}


class VideoSessionOutput:
    CATEGORY = "Techzilla/session"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "output"
    DESCRIPTION = "Return a snapshot of the active session's accepted timeline as native disk-backed VIDEO."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def IS_CHANGED(cls):
        return get_store().token(get_store().active())

    def output(self):
        store = get_store()
        session = store.active()
        if not session or not session["head"]:
            raise ValueError("Generate a session segment before rendering")
        return (timeline_video(session, store),)
