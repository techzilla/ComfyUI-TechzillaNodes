"""VIDEO adapters and independent streaming postprocessing nodes."""

from ..core.video_io import (
    VideoInfo, audio_for_video, file_video, iter_frames, rate, temp_video_path,
    video_info, write_video,
)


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
        path = temp_video_path()
        write_video(path, iter(images), info, audio)
        return (file_video(path, info),)


class VideoFilmGrain:
    CATEGORY = "Techzilla/video"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "apply"
    DESCRIPTION = "Apply seeded Gaussian film grain per frame and write a lossless RGB16 intermediate."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "strength": ("FLOAT", {"default": 0.005, "min": 0.0, "max": 0.2, "step": 0.001}),
            "saturation_mix": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
        }}

    def apply(self, video, strength, saturation_mix, seed):
        import torch

        if strength == 0:
            return (video,)
        info = video_info(video)
        audio = audio_for_video(video, info)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        def processed():
            for frame in iter_frames(video):
                h, w, _ = frame.shape
                mono = torch.randn((h, w, 1), generator=generator, dtype=torch.float32)
                chroma = torch.randn((h, w, 3), generator=generator, dtype=torch.float32)
                grain = mono * (1.0 - saturation_mix) + chroma * saturation_mix
                yield (frame + strength * grain).clamp(0, 1)
        path = temp_video_path()
        write_video(path, processed(), info, audio)
        return (file_video(path, info),)
