"""VIDEO adapters and independent streaming postprocessing nodes."""

from ..core.video_io import (
    VideoInfo, rate, write_temp_video,
)


from ..core.film_grain import lazy_grain_video


class ImageBatchToDiskVideo:
    CATEGORY = "Techzilla/video"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode an already-decoded IMAGE batch incrementally into an RGB16 FFV1 intermediate."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
            },
            "optional": {"audio": ("AUDIO",)},
        }

    def encode(self, images, fps, audio=None):
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Expected an RGB IMAGE batch")
        n, h, w, _ = images.shape
        info = VideoInfo(w, h, n, rate(fps))
        return (write_temp_video(iter(images), info, audio),)


class VideoFilmGrain:
    CATEGORY = "Techzilla/video"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "apply"
    DESCRIPTION = "Apply seeded Gaussian film grain lazily during video export."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "strength": ("FLOAT", {"default": 0.005, "min": 0.0, "max": 0.2, "step": 0.001}),
            "saturation_mix": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
        }}

    def apply(self, video, strength, saturation_mix, seed):
        if strength == 0:
            return (video,)
        return (lazy_grain_video(video, strength, saturation_mix, seed),)
