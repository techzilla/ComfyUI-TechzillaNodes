"""Techzilla custom-node registrations."""

from .video import ImageBatchToDiskVideo, VideoFilmGrain
from .relayvsr import RelayVSRVideoConditioning, RelayVSRStreamingDecode
from .session import VideoSessionContext, VideoSessionAppend, VideoSessionOutput

NODE_CLASS_MAPPINGS = {
    "TechzillaImageBatchToDiskVideo": ImageBatchToDiskVideo,
    "TechzillaVideoFilmGrain": VideoFilmGrain,
    "TechzillaRelayVSRVideoConditioning": RelayVSRVideoConditioning,
    "TechzillaRelayVSRStreamingDecode": RelayVSRStreamingDecode,
    "TechzillaVideoSessionContext": VideoSessionContext,
    "TechzillaVideoSessionAppend": VideoSessionAppend,
    "TechzillaVideoSessionOutput": VideoSessionOutput,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TechzillaImageBatchToDiskVideo": "Image Batch to Disk Video (Techzilla)",
    "TechzillaVideoFilmGrain": "Video Film Grain (Techzilla)",
    "TechzillaRelayVSRVideoConditioning": "RelayVSR Video Conditioning (Techzilla)",
    "TechzillaRelayVSRStreamingDecode": "RelayVSR Streaming Decode (Techzilla)",
    "TechzillaVideoSessionContext": "Video Session Context (Techzilla)",
    "TechzillaVideoSessionAppend": "Video Session Append (Techzilla)",
    "TechzillaVideoSessionOutput": "Video Session Output (Techzilla)",
}
