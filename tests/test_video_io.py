from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.session_store import SessionStore
from core import video_io, timeline

try:
    import av
    import torch
    HAS_VIDEO = True
except ImportError:
    HAS_VIDEO = False


class FileVideo:
    def __init__(self, path):
        self.path = path

    def get_stream_source(self):
        return self.path

    def get_active_trim_window(self):
        return 0.0, 0.0

    def get_frame_rate(self):
        return self._techzilla_info.fps


class ListVideo:
    def __init__(self, videos, complete_audio=None):
        self.videos = videos
        self.complete_audio = complete_audio


class ComponentsVideo:
    pass


@unittest.skipUnless(HAS_VIDEO, "Requires PyAV and PyTorch")
class VideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patcher = patch.object(video_io, "_api", return_value=SimpleNamespace(
            VideoFromFile=FileVideo, VideoFromList=ListVideo, VideoFromComponents=ComponentsVideo))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_rgb16_roundtrip_and_exact_pcm_audio(self):
        info = video_io.VideoInfo(64, 48, 5, Fraction(24))
        generator = torch.Generator().manual_seed(7)
        images = torch.rand((5, 48, 64, 3), generator=generator)
        audio = {"waveform": torch.rand((1, 2, 10000), generator=generator) * 2 - 1, "sample_rate": 48000}
        path = self.root / "master.mkv"
        video_io.write_video(path, iter(images), info, audio)
        result = torch.stack(list(video_io.iter_project_frames(path)))
        self.assertEqual(tuple(result.shape), tuple(images.shape))
        self.assertLessEqual(float((result - images).abs().max()), 0.5 / 65535 + 1e-7)
        video = video_io.file_video(path, info)
        torch.testing.assert_close(video_io.audio_for_video(video)["waveform"], audio["waveform"], rtol=0, atol=0)
        preview = self.root / "preview.mp4"
        video_io.write_video(preview, video_io.iter_frames(video), info, audio, preview=True)
        with av.open(str(preview)) as container:
            self.assertEqual(len(list(container.decode(video=0))), 5)

    def test_failed_write_does_not_publish(self):
        path = self.root / "broken.mkv"
        with self.assertRaises(ValueError):
            video_io.write_video(path, iter(torch.zeros(1, 48, 64, 3)),
                                 video_io.VideoInfo(64, 48, 2, Fraction(24)))
        self.assertFalse(path.exists())
        self.assertFalse(list(self.root.glob("*.part.mkv")))

    def test_tail_spans_segments_and_trim_aligns_audio(self):
        store = SessionStore(self.root / "sessions")
        session = store.create("Timeline")
        for index in range(2):
            frames = torch.full((4, 48, 64, 3), 0.25 + index * 0.5)
            audio = {"waveform": torch.full((1, 1, 8000), float(index)), "sample_rate": 48000}
            produced, info, aligned = timeline.prepare_append(store, session, frames, audio, tone_match=False)
            stage = store.stage(session["id"])
            video_io.write_video(stage, produced, info, aligned)
            session, _ = store.append(store.token(session), stage, {
                "width": 64, "height": 48, "frames": info.frames, "fps": 24,
                "audio_rate": 48000, "audio_channels": 1,
            })
        self.assertEqual(sum(t["frames"] for t in store.timeline(session)), 7)
        tail, audio = timeline.session_tail(store, session, 5)
        self.assertEqual(len(tail), 5)
        torch.testing.assert_close(tail[:2], torch.full_like(tail[:2], 0.25), rtol=0, atol=1e-5)
        torch.testing.assert_close(tail[2:], torch.full_like(tail[2:], 0.75), rtol=0, atol=1e-5)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 1, 10000))
        self.assertTrue((audio["waveform"][..., :4000] == 0).all())
        self.assertTrue((audio["waveform"][..., 4000:] == 1).all())
        output = video_io.timeline_video(session, store)
        self.assertEqual(video_io.video_info(output).frames, 7)
        self.assertEqual(len(list(video_io.iter_frames(output))), 7)

    def test_missing_audio_becomes_silence(self):
        info = video_io.VideoInfo(64, 48, 2, Fraction(24))
        audio = {"waveform": torch.ones(1, 1, 4000), "sample_rate": 48000}
        result = video_io.concatenate_audio([(None, info), (audio, info)])
        self.assertEqual(tuple(result["waveform"].shape), (1, 1, 8000))
        self.assertTrue((result["waveform"][..., :4000] == 0).all())
        self.assertTrue((result["waveform"][..., 4000:] == 1).all())


if __name__ == "__main__":
    unittest.main()
