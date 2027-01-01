"""Bounded frame I/O for standard VIDEO values and lossless project files."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import atexit
import contextlib
import logging
import json
import math
import threading
from time import perf_counter
import uuid
import weakref

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    frames: int
    fps: Fraction

    def __post_init__(self):
        if min(self.width, self.height, self.frames) <= 0 or self.fps <= 0:
            raise ValueError("Video must have positive dimensions, frame count and frame rate")


def rate(value) -> Fraction:
    return Fraction(str(value)).limit_denominator(100000)


def check_interrupt():
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


def _api():
    from comfy_api.latest import InputImpl

    return InputImpl


def file_video(path: str | Path, info: VideoInfo, *, lease=None):
    base = _api().VideoFromFile
    video = (_managed_video_type(base) if lease is not None else base)(str(path))
    if lease is not None:
        video._techzilla_lease = lease
    # Native objects retain normal VIDEO semantics. The hints avoid rescanning
    # files we have just written and select their exact RGB16 read path.
    video._techzilla_info = info
    return video


def timeline_video(session: dict, store, takes: list[dict] | None = None):
    takes = store.timeline(session) if takes is None else takes
    if not takes:
        raise ValueError("The active session has no generated segments")
    videos = [
        file_video(store.segment_path(session["id"], t["id"]),
                   VideoInfo(t["width"], t["height"], t["frames"], Fraction(t["fps"])))
        for t in takes
    ]
    if len(videos) == 1:
        return videos[0]
    # ComfyUI's native list represents the logical timeline without joining
    # images. Its complete_audio override also handles silent segments.
    joint_audio = concatenate_audio([(audio_for_video(v), video_info(v)) for v in videos])
    return _api().VideoFromList(videos, complete_audio=joint_audio)


# Keep only paths which could not be unlinked (e.g. a Windows file handle is
# temporarily open). Never scan or delete arbitrary files in the temp directory.
_pending_temp_cleanup: set[Path] = set()
_temp_cleanup_lock = threading.Lock()


def _delete_temp_video(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        with _temp_cleanup_lock:
            _pending_temp_cleanup.add(path)
        logging.getLogger(__name__).debug("Temporary video cleanup deferred: %s", path, exc_info=True)


def _retry_temp_cleanup():
    with _temp_cleanup_lock:
        pending = tuple(_pending_temp_cleanup)
        _pending_temp_cleanup.clear()
    for path in pending:
        _delete_temp_video(path)


# Give deferred deletions another opportunity during orderly shutdown.
# weakref.finalize also runs remaining live-source callbacks on exit.
atexit.register(_retry_temp_cleanup)


class _TemporaryVideoLease:
    """Own one temporary file independently of the filename passed to PyAV."""

    def __init__(self, path: Path):
        self._cleanup = weakref.finalize(self, _delete_temp_video, Path(path))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


@lru_cache(maxsize=None)
def _managed_video_type(base):
    """Extend the native file VIDEO without changing its source-string type."""

    class ManagedVideoFromFile(base):
        __slots__ = ()  # Preserve the layout of ComfyUI's Python VideoFromFile.

        def _retain_view(self, view):
            if view is None or view is self:
                return view
            # Native trim/crop constructors return a new VideoFromFile with all
            # their timing/crop state already populated. Preserve that exact
            # state and adopt the view into the same managed class. In particular,
            # do not copy the untrimmed frame-count hint to transformed views.
            if type(view) is base:
                view.__class__ = type(self)
            if not isinstance(view, ManagedVideoFromFile):
                raise TypeError("Native video view is not a compatible file VIDEO")
            view._techzilla_lease = self._techzilla_lease
            return view

        def as_trimmed(self, *args, **kwargs):
            return self._retain_view(super().as_trimmed(*args, **kwargs))

        def as_cropped(self, *args, **kwargs):
            return self._retain_view(super().as_cropped(*args, **kwargs))

    return ManagedVideoFromFile


def temp_video_path() -> Path:
    import folder_paths

    directory = Path(folder_paths.get_temp_directory()) / "techzilla"
    directory.mkdir(parents=True, exist_ok=True)
    return (directory / f"{uuid.uuid4().hex}.mkv").absolute()


def write_temp_video(frames, info: VideoInfo, audio=None):
    """Encode an owned temporary VIDEO; cached native references keep it alive."""
    _retry_temp_cleanup()
    path = temp_video_path()
    lease = _TemporaryVideoLease(path)
    try:
        write_video(path, frames, info, audio)
        return file_video(path, info, lease=lease)
    except BaseException:
        lease._cleanup()
        raise


def _torch():
    import torch

    return torch


def _as_numpy(frame) -> np.ndarray:
    if hasattr(frame, "detach"):
        frame = frame.detach().float().cpu().numpy()
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected an H×W×3 RGB frame (alpha is not supported)")
    return np.asarray(array, dtype=np.float32)


def _tensor(array):
    torch = _torch()
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected RGB frames; alpha video is not supported")
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    elif array.dtype == np.uint16:
        array = array.astype(np.float32) / 65535.0
    else:
        array = array.astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(array))


class _AlphaSink:
    def append(self, value):
        raise ValueError("Alpha-channel videos are not supported by Techzilla streaming nodes")


def iter_project_frames(path):
    """Decode exactly the RGB16 samples stored by our FFV1 writer."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            check_interrupt()
            yield _tensor(frame.to_ndarray(format="rgb48le"))


def iter_frames(video):
    """Yield CPU RGB float32 HWC tensors, never materialize an unknown VIDEO."""
    private_iter = getattr(video, "_techzilla_iter_frames", None)
    if callable(private_iter):
        yield from private_iter()
        return
    api = _api()
    if isinstance(video, api.VideoFromList):
        first = rate(video.videos[0].get_frame_rate())
        for part in video.videos:
            if rate(part.get_frame_rate()) != first:
                raise ValueError("Streaming mixed-frame-rate VIDEO lists is not supported yet")
            yield from iter_frames(part)
        return
    if isinstance(video, api.VideoFromFile) and getattr(video, "_techzilla_info", None) is not None:
        yield from iter_project_frames(video.get_stream_source())
        return
    # Future native API, once available. Unknown subclasses may eagerly decode
    # in the default method, so only accept explicit overrides of the base API.
    chunked = getattr(video, "decode_chunked", None)
    if callable(chunked):
        from comfy_api.latest import Input
        implementation = getattr(type(video), "decode_chunked", None)
        base_implementation = getattr(Input.Video, "decode_chunked", None)
        if implementation is not base_implementation:
            for chunk in chunked(chunk_frames=4):
                if getattr(chunk, "alpha", None) is not None:
                    raise ValueError("Alpha-channel videos are not supported")
                for frame in chunk.images:
                    check_interrupt()
                    yield frame.detach().float().cpu()
            return
    if isinstance(video, api.VideoFromComponents):
        components = video.get_components()  # already-materialized IMAGE, not a file
        if components.alpha is not None or components.images.shape[-1] != 3:
            raise ValueError("Alpha-channel videos are not supported")
        for frame in components.images:
            check_interrupt()
            yield frame.detach().float().cpu()
        return
    if (type(video) in (api.VideoFromFile, _managed_video_type(api.VideoFromFile))
            and hasattr(video, "_decode_frames")):
        # Reuse ComfyUI's current decoder for trim, crop, rotation and color conversion.
        # The private method is a compatibility bridge until decode_chunked lands.
        import av

        with av.open(video.get_stream_source(), mode="r") as container:
            stream = video._get_first_video_stream(container)
            stream.thread_type = "AUTO"
            for frame in video._decode_frames(container, stream, None, [], _AlphaSink()):
                check_interrupt()
                yield _tensor(frame)
        return
    raise TypeError("VIDEO has no supported incremental decoder; use a native file VIDEO or Image Batch to Disk Video")


def video_info(video, exact: bool = True) -> VideoInfo:
    hint = getattr(video, "_techzilla_info", None)
    if hint is not None:
        return hint
    api = _api()
    if isinstance(video, api.VideoFromList):
        infos = [video_info(v, exact) for v in video.videos]
        first = infos[0]
        if any((i.width, i.height, i.fps) != (first.width, first.height, first.fps) for i in infos):
            raise ValueError("Timeline has incompatible frame dimensions or rates")
        return VideoInfo(first.width, first.height, sum(i.frames for i in infos), first.fps)
    if isinstance(video, api.VideoFromComponents):
        components = video.get_components()
        n, h, w, _ = components.images.shape
        return VideoInfo(w, h, n, rate(components.frame_rate))
    if not exact:
        width, height = video.get_dimensions()
        return VideoInfo(width, height, int(video.get_frame_count()), rate(video.get_frame_rate()))
    # Container frame-count metadata can be approximate. Counting one streaming
    # pass avoids using the wrong final keyframe or silently truncating footage.
    count = 0
    width = height = 0
    for frame in iter_frames(video):
        h, w = frame.shape[:2]
        if count and (w, h) != (width, height):
            raise ValueError("Video changes resolution mid-stream")
        width, height = w, h
        count += 1
    return VideoInfo(width, height, count, rate(video.get_frame_rate()))


def samples_at(frames: int, fps: Fraction, sample_rate: int) -> int:
    return round(Fraction(frames * sample_rate, 1) / fps)


def audio_array(audio, frames: int, fps: Fraction, *, trim_frames: int = 0):
    if audio is None:
        return None, None
    sample_rate = int(audio["sample_rate"])
    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2, 6) or sample_rate <= 0:
        raise ValueError("Expected AUDIO with one batch, mono/stereo/5.1 and a valid sample rate")
    offset = samples_at(trim_frames, fps, sample_rate)
    count = samples_at(frames, fps, sample_rate)
    out = waveform[0, :, offset:offset + count]
    if out.shape[-1] < count:
        out = np.pad(out, ((0, 0), (0, count - out.shape[-1])))
    return np.ascontiguousarray(out, dtype=np.float32), sample_rate


def _audio_dict(waveform: np.ndarray, sample_rate: int):
    return {"waveform": _torch().from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)).unsqueeze(0),
            "sample_rate": int(sample_rate)}


def read_file_audio(video):
    """Decode just audio, respecting a native file's trim window."""
    import av

    start, duration = video.get_active_trim_window()
    with av.open(video.get_stream_source(), mode="r") as container:
        streams = [s for s in container.streams.audio if s.codec_context is not None]
        if not streams:
            return None
        stream = streams[-1]
        sr = int(stream.codec_context.sample_rate or 0)
        if sr <= 0:
            raise ValueError("Audio stream has no sample rate")
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout.name, rate=sr)
        pieces = []
        cursor = 0
        start_sample = round(start * sr)
        end_sample = round((start + duration) * sr) if duration else None
        for frame in container.decode(stream):
            check_interrupt()
            for converted in resampler.resample(frame):
                array = converted.to_ndarray()
                # Preserve timeline relative to the decoded stream; file masters
                # start at zero and have contiguous PCM audio.
                frame_start = cursor
                cursor += converted.samples
                left = max(0, start_sample - frame_start)
                right = min(converted.samples, end_sample - frame_start) if end_sample is not None else converted.samples
                if right > left:
                    pieces.append(array[..., left:right].copy())
            if end_sample is not None and cursor >= end_sample:
                break
        if not pieces:
            return None
        return _audio_dict(np.concatenate(pieces, axis=1), sr)


def concatenate_audio(parts):
    reference = next((audio for audio, _ in parts if audio is not None), None)
    if reference is None:
        return None
    sr = int(reference["sample_rate"])
    channels = reference["waveform"].shape[1]
    pieces = []
    for audio, info in parts:
        n = samples_at(info.frames, info.fps, sr)
        if audio is None:
            pieces.append(np.zeros((channels, n), dtype=np.float32))
        else:
            array, sample_rate = audio_array(audio, info.frames, info.fps)
            if sample_rate != sr or array.shape[0] != channels:
                raise ValueError("Audio sample rate or channel layout changed across the timeline")
            pieces.append(array)
    return _audio_dict(np.concatenate(pieces, axis=1), sr)


def audio_for_video(video, info=None):
    api = _api()
    if isinstance(video, api.VideoFromList):
        complete = getattr(video, "complete_audio", None)
        if complete is not None:
            return complete
        return concatenate_audio([(audio_for_video(v), video_info(v)) for v in video.videos])
    if isinstance(video, api.VideoFromComponents):
        return video.get_components().audio
    if isinstance(video, api.VideoFromFile):
        # Own files have PCM, so avoid any implicit full-frame decode.
        return read_file_audio(video)
    method = getattr(video, "get_audio", None)
    if callable(method):
        from comfy_api.latest import Input
        if getattr(type(video), "get_audio", None) is not getattr(Input.Video, "get_audio", None):
            return method()
    raise TypeError("VIDEO does not expose a supported audio-only reader")


def h264_export_options(info, *, bit_depth=None, crf=None, preset=None,
                        chroma_subsampling=None, metadata=None):
    """Resolve the native MP4/H.264 settings supported by our SDR writer.

    Unhandled requests go through the native exporter on a lazy FFV1 file.
    Preserve the original RGB16 intermediate's depth as far as x264 supports.
    """
    import av

    subsampling = chroma_subsampling or "420"
    if subsampling not in ("420", "422", "444"):
        return None
    if (subsampling in ("420", "422") and info.width % 2
            or subsampling == "420" and info.height % 2):
        return None
    try:
        formats = av.codec.Codec("libx264", "w").video_formats
    except (ValueError, RuntimeError):
        return None
    if not formats:
        return None
    candidates = {
        f.components[0].bits: f.name for f in formats
        if f.name.startswith("yuv" + subsampling + "p") and f.name.endswith(("p", "le"))
    }
    if not candidates:
        return None
    depth = 16 if bit_depth is None else bit_depth
    selected = max((n for n in candidates if n <= depth), default=min(candidates))
    options = {"crf": str(18 if crf is None else crf)}
    if preset is not None:
        options["preset"] = preset
    return {"pix_fmt": candidates[selected], "options": options, "metadata": metadata}


def write_video(path, frames, info: VideoInfo, audio=None, *, preview=False, export=None):
    """Incrementally encode normalized RGB frames and PCM audio (AAC in MP4).

    The master is FFV1 RGB16: lossless after initial float-to-uint16 quantization.
    Use a sibling staging path so incomplete files cannot become visible.
    """
    import av

    if preview and export is not None:
        raise ValueError("Preview and final export are mutually exclusive")
    compressed = preview or export is not None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.parent / f".{path.stem}-{uuid.uuid4().hex}.part{path.suffix}"
    waveform, sr = audio_array(audio, info.frames, info.fps)
    count = 0
    layout = None
    start_time = perf_counter()
    try:
        with av.open(str(pending), mode="w", format="mp4" if compressed else "matroska",
                     options={"movflags": "use_metadata_tags+faststart"} if export is not None
                     else {"movflags": "+faststart"} if preview else {}) as output:
            if export is not None:
                for key, value in (export["metadata"] or {}).items():
                    output.metadata[key] = value if isinstance(value, str) else json.dumps(value)
            video_stream = output.add_stream("libx264" if compressed else "ffv1", rate=info.fps)
            video_stream.codec_context.width = info.width
            video_stream.codec_context.height = info.height
            if preview and (info.width % 2 or info.height % 2):
                raise ValueError("H.264 preview requires even frame dimensions")
            video_stream.codec_context.pix_fmt = (
                export["pix_fmt"] if export is not None else "yuv420p" if preview else "gbrp16le")
            video_stream.codec_context.options = (
                export["options"] if export is not None else
                {"crf": "20", "preset": "veryfast"} if preview else {"level": "3", "slicecrc": "1"})
            video_stream.codec_context.color_primaries = 1
            video_stream.codec_context.color_trc = 13
            video_stream.codec_context.colorspace = 1 if compressed else 0
            video_stream.codec_context.color_range = 1 if compressed else 2
            audio_stream = None
            if waveform is not None:
                layout = {1: "mono", 2: "stereo", 6: "5.1"}[waveform.shape[0]]
                audio_stream = output.add_stream("aac" if compressed else "pcm_f32le", rate=sr, layout=layout)
            audio_cursor = 0

            def write_audio_until(end):
                nonlocal audio_cursor
                if audio_stream is None:
                    return
                while audio_cursor < end:
                    stop = min(end, audio_cursor + 4096)
                    plane = waveform[:, audio_cursor:stop]
                    if compressed:
                        audio_frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(plane), format="fltp", layout=layout)
                    else:
                        audio_frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(plane.T.reshape(1, -1)), format="flt", layout=layout)
                    audio_frame.sample_rate = sr
                    audio_frame.time_base = Fraction(1, sr)
                    audio_frame.pts = audio_cursor
                    output.mux(audio_stream.encode(audio_frame))
                    audio_cursor = stop

            progress = None
            if export is not None:
                try:
                    from comfy.utils import ProgressBar
                    progress = ProgressBar(info.frames)
                except ImportError:
                    pass
            for count, rgb in enumerate(frames, 1):
                check_interrupt()
                if count > info.frames:
                    raise ValueError("Decoded more frames than expected")
                image = _as_numpy(rgb)
                if image.shape[:2] != (info.height, info.width):
                    raise ValueError("Video dimensions changed during encoding")
                if preview:
                    pixels = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
                    avframe = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    avframe = avframe.reformat(format="yuv420p", dst_colorspace="ITU709")
                else:
                    pixels = np.rint(np.clip(image, 0, 1) * 65535).astype(np.uint16)
                    avframe = av.VideoFrame.from_ndarray(pixels, format="rgb48le")
                    if export is not None:
                        avframe.color_range = 2
                        avframe = avframe.reformat(format=export["pix_fmt"], dst_colorspace="ITU709")
                    else:
                        avframe = avframe.reformat(format="gbrp16le")
                avframe.pts = count - 1
                avframe.time_base = Fraction(1, 1) / info.fps
                avframe.color_primaries = 1
                avframe.color_trc = 13
                avframe.colorspace = 1 if compressed else 0
                avframe.color_range = 1 if compressed else 2
                output.mux(video_stream.encode(avframe))
                if waveform is not None:
                    write_audio_until(min(waveform.shape[-1], samples_at(count, info.fps, sr)))
                if progress is not None:
                    progress.update(1)
            if count != info.frames:
                raise ValueError(f"Expected {info.frames} frames, received {count}")
            output.mux(video_stream.encode(None))
            if audio_stream is not None:
                write_audio_until(waveform.shape[-1])
                output.mux(audio_stream.encode(None))
        pending.replace(path)
        if export is not None:
            logging.getLogger(__name__).info("Streaming MP4 export: %d frames in %.2fs",
                                             count, perf_counter() - start_time)
    finally:
        pending.unlink(missing_ok=True)
        close = getattr(frames, "close", None)
        if callable(close):
            close()
    return path
