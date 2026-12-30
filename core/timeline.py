"""Read just a session tail, and prepare an appended segment."""

from __future__ import annotations

from collections import deque
from fractions import Fraction

from .video_io import (
    VideoInfo, audio_array, audio_for_video, concatenate_audio, file_video,
    iter_frames, samples_at, _audio_dict, write_video,
)


def take_video(store, session, take):
    return file_video(
        store.segment_path(session["id"], take["id"]),
        VideoInfo(take["width"], take["height"], take["frames"], Fraction(take["fps"])),
    )


def session_tail(store, session: dict, length: int):
    """Decode only the segment files intersecting the last length frames."""
    import torch

    timeline = store.timeline(session)
    if not timeline:
        return None, None
    selected = []
    remaining = max(1, int(length))
    for take in reversed(timeline):
        count = min(remaining, take["frames"])
        selected.append((take, count))
        remaining -= count
        if remaining == 0:
            break

    images = []
    audio_parts = []
    for take, count in reversed(selected):
        video = take_video(store, session, take)
        kept = deque(maxlen=count)
        for frame in iter_frames(video):
            kept.append(frame)
        if len(kept) != count:
            raise ValueError("Session segment is incomplete or damaged")
        images.extend(kept)
        info = VideoInfo(take["width"], take["height"], count, Fraction(take["fps"]))
        full_audio = audio_for_video(video)
        tail_audio = None
        if full_audio is not None:
            array, sr = audio_array(full_audio, count, info.fps, trim_frames=take["frames"] - count)
            tail_audio = _audio_dict(array, sr)
        audio_parts.append((tail_audio, info))

    return torch.stack(images), concatenate_audio(audio_parts)


def prepare_append(store, session, images, audio, trim_first=True, tone_match=True, fade_frames=24):
    """Trim the duplicate boundary frame and optionally match join luminance.

    Prior segments are never modified. Tone correction is a simple fading
    luminance offset, not a reproduction of another node pack's algorithm.
    """
    import torch

    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError("Expected a non-empty IMAGE batch of RGB frames")
    drop = int(bool(session["head"] and trim_first))
    if len(images) <= drop:
        raise ValueError("Generation contains no frames after boundary trim")
    _, height, width, _ = images.shape
    if session["width"] is not None and (width, height) != (session["width"], session["height"]):
        raise ValueError("Generation resolution must stay constant within a session")
    info = VideoInfo(width, height, len(images) - drop, Fraction(session["fps"]))
    offset = 0.0
    if session["head"] and tone_match:
        tail, _ = session_tail(store, session, 1)
        weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32)
        old_luma = (tail[-1].float().cpu() * weights).sum(-1).mean()
        new_luma = (images[0].detach().float().cpu() * weights).sum(-1).mean()
        offset = float((old_luma - new_luma).clamp(-0.15, 0.15))
    def frames():
        for i in range(info.frames):
            frame = images[i + drop].detach()
            if offset and fade_frames > 0 and i < fade_frames:
                factor = 1.0 - i / fade_frames
                frame = (frame.float() + offset * factor).clamp(0.0, 1.0)
            yield frame
    aligned_audio = None
    if audio is not None:
        array, sr = audio_array(audio, info.frames, info.fps, trim_frames=drop)
        aligned_audio = _audio_dict(array, sr)
    return frames(), info, aligned_audio
