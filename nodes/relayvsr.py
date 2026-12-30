"""RelayVSR conditioning and streaming decode using stock model/latent sockets."""

from contextlib import nullcontext

from ..core.relay import keyframe_images, relay_frames
from ..core.video_io import (
    VideoInfo, audio_for_video, file_video, iter_frames, temp_video_path, video_info, write_video,
)


class RelayVSRVideoConditioning:
    CATEGORY = "Techzilla/RelayVSR"
    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "condition"
    DESCRIPTION = "Read sparse RelayVSR keyframes from VIDEO and create stock conditioning and empty latent."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "video": ("VIDEO",),
                             "unload_models_before_sampling": ("BOOLEAN", {"default": False})}}

    def condition(self, model, video, unload_models_before_sampling=False):
        import torch
        import comfy.model_management as mm
        from comfy.ldm.wan.model_vsr import relay_keyframes, relay_latent_size

        diffusion = model.model.diffusion_model
        for attribute in ("positive_conditioning", "latent_stride"):
            if not hasattr(diffusion, attribute):
                raise ValueError("Use a RelayVSR diffusion model")
        if unload_models_before_sampling:
            import gc
            mm.unload_all_models()
            mm.soft_empty_cache()
            gc.collect()
        info = video_info(video)
        indices = relay_keyframes(info.frames)
        keyframes = keyframe_images(video, info, indices)
        positive = [[diffusion.positive_conditioning.unsqueeze(0).clone(), {"lq_images": keyframes}]]
        latent_hw = relay_latent_size(info.height, info.width, diffusion.latent_stride)
        latent = torch.zeros(
            (1, model.model.latent_format.latent_channels, len(indices), *latent_hw),
            device=mm.intermediate_device(),
        )
        return (positive, {"samples": latent})


class RelayVSRStreamingDecode:
    CATEGORY = "Techzilla/RelayVSR"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "decode"
    DESCRIPTION = "Decode RelayVSR's native overlapping windows to disk without an upscaled IMAGE tensor."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "samples": ("LATENT",),
            "video": ("VIDEO",),
            "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    def decode(self, vae, samples, video, detail):
        import torch
        import comfy.model_management as mm
        import comfy.utils
        from comfy.ldm.wan.model_vsr import RelayFlash, relay_keyframes, relay_latent_size

        vae.throw_exception_if_invalid()
        decoder = vae.first_stage_model
        if not isinstance(decoder, RelayFlash):
            raise ValueError("Use the matching RelayVSR Flash VAE (2× or 4×)")
        info = video_info(video)
        indices = relay_keyframes(info.frames)
        latent = samples["samples"]
        expected = (len(indices), *relay_latent_size(info.height, info.width, decoder.latent_stride))
        if latent.ndim != 5 or latent.shape[0] != 1 or tuple(latent.shape[2:]) != expected:
            raise ValueError("RelayVSR latent does not fit this source or Flash VAE; use matching model, VAE and source")
        output_info = VideoInfo(
            info.width * decoder.upscale_factor, info.height * decoder.upscale_factor, info.frames, info.fps
        )
        audio = audio_for_video(video, info)
        path = temp_video_path()
        try:
            import comfy.model_prefetch
            pause = comfy.model_prefetch.pause_malloc_graph
        except (ImportError, AttributeError):
            pause = nullcontext

        # Use the stock VAE memory estimate and model manager, but not VAE.decode:
        # that wrapper preallocates the whole upscaled output on the host.
        with torch.inference_mode(), mm.cuda_device_context(vae.device):
            with pause():
                mm.load_models_gpu([vae.patcher],
                    memory_required=vae.memory_used_decode(latent.shape, vae.vae_dtype),
                    force_full_load=vae.disable_offload)
            latent = latent.to(device=vae.device, dtype=vae.vae_dtype)
            frames = relay_frames(decoder, latent, iter_frames(video), info, indices, detail,
                                  vae.vae_output_dtype(), comfy.utils.ProgressBar(info.frames))
            write_video(path, frames, output_info, audio)
        return (file_video(path, output_info),)
