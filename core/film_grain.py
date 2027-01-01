"""Lazy, bounded-memory film grain for ComfyUI's VIDEO interface."""

from functools import lru_cache
from itertools import islice
import logging
from pathlib import Path
from time import perf_counter

from . import video_io

log = logging.getLogger(__name__)


def _grain_device(info, batch_size):
    import torch

    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        from comfy.model_management import get_torch_device
        device = torch.device(get_torch_device())
    except ImportError:
        device = torch.device("cuda")
    if device.type != "cuda":
        return torch.device("cpu")
    # Reserve room for the stacked RGB batch, mono/chroma noise and copies.
    # Do not evict models merely for postprocessing; CPU remains a valid path.
    needed = info.width * info.height * 4 * (3 * batch_size + 8)
    try:
        free = torch.cuda.mem_get_info(device)[0]
    except RuntimeError:
        return torch.device("cpu")
    if free < needed + 128 * 1024**2:
        return torch.device("cpu")
    return device


def grain_frames(source, info, strength, saturation_mix, seed):
    """Yield CPU RGB float32 frames with a fresh, reproducible RNG per pass."""
    import torch

    # Cap host/GPU batch size even for very large upscaled frames.
    batch_size = max(1, min(4, (128 * 1024**2) // (info.width * info.height * 12)))
    device = _grain_device(info, batch_size)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    decode_seconds = grain_seconds = consumer_seconds = 0.0
    count = 0
    frames = iter(video_io.iter_frames(source))
    try:
        while True:
            start = perf_counter()
            batch = list(islice(frames, batch_size))
            decode_seconds += perf_counter() - start
            if not batch:
                break
            video_io.check_interrupt()
            start = perf_counter()
            # Process in frame order to preserve the original CPU RNG sequence
            # independently of the chosen batch size.
            with torch.no_grad():
                pixels = torch.stack(batch).to(device=device, dtype=torch.float32)
                for frame in pixels:
                    h, w, _ = frame.shape
                    mono = torch.randn((h, w, 1), generator=generator, device=device, dtype=torch.float32)
                    chroma = torch.randn((h, w, 3), generator=generator, device=device, dtype=torch.float32)
                    grain = mono * (1.0 - saturation_mix) + chroma * saturation_mix
                    frame.add_(strength * grain).clamp_(0, 1)
                del frame, mono, chroma, grain
                pixels = pixels.cpu()
            grain_seconds += perf_counter() - start
            count += len(batch)
            start = perf_counter()
            yield from pixels
            consumer_seconds += perf_counter() - start
    finally:
        close = getattr(frames, "close", None)
        if callable(close):
            close()
        log.info("Film grain (%s): %d frames; decode %.2fs, grain %.2fs, downstream %.2fs",
                 device, count, decode_seconds, grain_seconds, consumer_seconds)


def _enum_value(value):
    return getattr(value, "value", value)


@lru_cache(maxsize=None)
def _grain_video_type(base):
    # Resolve the actual ComfyUI base at runtime so package discovery and
    # standalone repository tests do not require importing ComfyUI.
    class VideoWithFilmGrain(base):
        def __init__(self, source, strength, saturation_mix, seed):
            self.source = source
            self.strength = strength
            self.saturation_mix = saturation_mix
            self.seed = seed
            self._info = None
            self._materialized = None

        @property
        def _techzilla_info(self):
            if self._info is None:
                self._info = video_io.video_info(self.source)
            return self._info

        def _techzilla_iter_frames(self):
            return grain_frames(self.source, self._techzilla_info,
                                self.strength, self.saturation_mix, self.seed)

        def get_dimensions(self):
            info = self._techzilla_info
            return info.width, info.height

        def get_frame_count(self):
            return self._techzilla_info.frames

        def get_frame_rate(self):
            return self._techzilla_info.fps

        def get_duration(self):
            return float(self.get_frame_count() / self.get_frame_rate())

        def get_bit_depth(self):
            return 16

        def get_color_space(self):
            return "sRGB"

        def get_chroma_subsampling(self):
            return None

        def get_audio(self):
            return video_io.audio_for_video(self.source, self._techzilla_info)

        def _disk_video(self):
            # Only consumers that require a concrete source file or native
            # transforms pay for the legacy lossless intermediate. Retain the
            # managed VIDEO so its temporary file stays alive.
            if self._materialized is None:
                self._materialized = video_io.write_temp_video(
                    self._techzilla_iter_frames(), self._techzilla_info, self.get_audio())
            return self._materialized

        def get_components(self):
            return self._disk_video().get_components()

        def get_stream_source(self):
            return self._disk_video().get_stream_source()

        def get_container_format(self):
            return self._disk_video().get_container_format()

        def as_trimmed(self, *args, **kwargs):
            return self._disk_video().as_trimmed(*args, **kwargs)

        def as_cropped(self, *args, **kwargs):
            return self._disk_video().as_cropped(*args, **kwargs)

        def save_to(self, path, format=None, codec=None, metadata=None, **options):
            # Native SaveVideo is deliberately unmodified. Its call to this
            # method lets us apply grain during the final streaming encode.
            fmt, enc = _enum_value(format), _enum_value(codec)
            direct = (
                isinstance(path, (str, Path))
                and (fmt == "mp4" or
                     (fmt in (None, "auto") and Path(path).suffix.lower() == ".mp4"))
                and enc in (None, "auto", "h264")
                and set(options) <= {"bit_depth", "crf", "color_space", "preset", "chroma_subsampling"}
                and options.get("color_space") in (None, "sRGB")
            )
            if direct:
                info = self._techzilla_info
                export = video_io.h264_export_options(
                    info, bit_depth=options.get("bit_depth"), crf=options.get("crf"),
                    preset=options.get("preset"), chroma_subsampling=options.get("chroma_subsampling"),
                    metadata=metadata)
                if export is not None:
                    video_io.write_video(path, self._techzilla_iter_frames(), info,
                                         self.get_audio(), export=export)
                    return
            # All other containers/codecs/advanced options use the same native
            # exporter as before, without allocating all frames.
            kwargs = dict(options)
            if format is not None:
                kwargs["format"] = format
            if codec is not None:
                kwargs["codec"] = codec
            if metadata is not None:
                kwargs["metadata"] = metadata
            return self._disk_video().save_to(path, **kwargs)

    return VideoWithFilmGrain


def lazy_grain_video(source, strength, saturation_mix, seed):
    from comfy_api.latest import Input

    return _grain_video_type(Input.Video)(source, strength, saturation_mix, seed)
