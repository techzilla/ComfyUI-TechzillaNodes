"""RelayFlash streaming adapter built on ComfyUI's installed model methods."""

from __future__ import annotations

from contextlib import closing

from .video_io import check_interrupt, iter_frames


def overlapping_windows(frames, indices):
    """Read each source once, retaining the shared boundary between windows."""
    source = iter(frames)
    previous = None
    position = 0
    try:
        for left, right in zip(indices, indices[1:] or indices):
            if left != position or right < left:
                raise ValueError("Invalid RelayVSR keyframe sequence")
            window = []
            if previous is not None:
                window.append(previous)
            needed = right - left + 1 - len(window)
            for _ in range(needed):
                try:
                    window.append(next(source))
                except StopIteration as error:
                    raise ValueError("Source video ended before the expected keyframe") from error
            if not window:
                raise ValueError("Empty RelayVSR source window")
            previous = window[-1]
            position = right
            yield left, right, window
        try:
            next(source)
        except StopIteration:
            return
        raise ValueError("Source video contains more frames than conditioning expected")
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()


def keyframe_images(video, info, indices):
    """Materialize only the sparse source keyframes needed by the sampler."""
    import torch

    result = torch.empty((len(indices), info.height, info.width, 3), dtype=torch.float32)
    next_index = 0
    total = 0
    for i, frame in enumerate(iter_frames(video)):
        total += 1
        if next_index < len(indices) and i == indices[next_index]:
            if tuple(frame.shape) != (info.height, info.width, 3):
                raise ValueError("Source frame dimensions changed")
            result[next_index].copy_(frame)
            next_index += 1
    if total != info.frames or next_index != len(indices):
        raise ValueError("Source video frame count changed during conditioning")
    return result


def relay_frames(decoder, latent, source, info, indices, detail, output_dtype, progress=None):
    """Use RelayFlash's per-frame and keyframe-conditioning primitives.

    The shared keyframe is decoded again when history resets at the start of a
    window, but it is emitted only once. No full upscaled tensor is allocated.
    """
    import torch
    import torch.nn.functional as F

    if len(indices) != latent.shape[2]:
        raise ValueError("RelayVSR latent keyframe count does not match the source")
    grid_h, grid_w = latent.shape[-2:]
    device = latent.device
    current_rope = decoder.grid_rope(0, grid_h, grid_w, device)
    past_rope = decoder.grid_rope(-1, grid_h, grid_w, device)
    previous_condition = decoder.prepare_condition(latent[:, :, 0], current_rope)
    count = 0
    windows = overlapping_windows(source, indices)
    try:
        for window_number, (left, right, frames) in enumerate(windows):
            check_interrupt()
            other = min(window_number + 1, len(indices) - 1)
            next_condition = decoder.prepare_condition(latent[:, :, other], current_rope)
            conditions = list(zip(previous_condition, next_condition))
            history = [None for _ in decoder.backbone.blocks]
            lr = torch.stack(frames).to(device=device).movedim(-1, 1)
            if lr.shape[-2:] != (info.height, info.width):
                raise ValueError("Source frame dimensions changed")
            lr = lr * 2.0 - 1.0
            padding = (0, grid_w * decoder.latent_stride - info.width, 0, grid_h * decoder.latent_stride - info.height)
            if min(padding) < 0:
                raise ValueError("Latent dimensions do not fit the source video")
            lr = F.pad(lr, padding, mode="replicate")
            for i in range(len(frames)):
                check_interrupt()
                decoded, history = decoder.decode_frame(
                    lr[i:i + 1], latent.dtype, current_rope, past_rope, conditions, history, detail
                )
                if window_number and i == 0:
                    continue
                out_height = info.height * decoder.upscale_factor
                out_width = info.width * decoder.upscale_factor
                image = (decoded[0, :, :out_height, :out_width] + 1.0) / 2.0
                yield image.clamp(0, 1).movedim(0, -1).to(dtype=output_dtype, device="cpu").float()
                count += 1
                if progress:
                    progress.update(1)
            previous_condition = next_condition
        if count != info.frames:
            raise ValueError(f"RelayVSR produced {count} frames instead of {info.frames}")
    finally:
        windows.close()
