from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy
import gc
import unittest

import numpy as np
from unittest.mock import patch

from core.session_store import SessionStore
from core import video_io, timeline

try:
    import av
    HAS_AV = True
except ImportError:
    HAS_AV = False
try:
    import torch
    HAS_VIDEO = HAS_AV
except ImportError:
    HAS_VIDEO = False


class FileVideo:
    def __init__(self, path):
        # Some PyAV builds reject str subclasses in Container.__cinit__.
        if type(path) is not str:
            raise TypeError("Expected exact str")
        self.path = path

    def get_stream_source(self):
        return self.path

    def as_trimmed(self):
        # The native implementation constructs another VideoFromFile from the same source.
        return FileVideo(self.get_stream_source())

    def as_cropped(self):
        return FileVideo(self.get_stream_source())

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


class TempVideoLifetimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "intermediate.mkv"
        self.info = video_io.VideoInfo(64, 48, 2, Fraction(24))
        api = SimpleNamespace(VideoFromFile=FileVideo, VideoFromList=ListVideo)
        for patcher in (patch.object(video_io, "_api", return_value=api),
                        patch.object(video_io, "temp_video_path", return_value=self.path),
                        patch.object(video_io, "write_video", side_effect=self.write_stub)):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def write_stub(path, frames, info, audio):
        path.write_bytes(b"encoded video")

    def test_cached_video_and_derived_views_keep_file_alive(self):
        video = video_io.write_temp_video((), self.info)
        cache = {"output": video}
        view = video.as_trimmed()
        cropped = view.as_cropped()
        copied = copy.deepcopy(cropped)
        timeline = ListVideo([cropped])
        self.assertIs(type(video.get_stream_source()), str)
        self.assertEqual(video.get_stream_source(), copied.get_stream_source())
        self.assertIs(video._techzilla_lease, copied._techzilla_lease)
        self.assertFalse(hasattr(cropped, "_techzilla_info"))
        del video, view, cropped
        gc.collect()
        self.assertTrue(self.path.exists())
        cache.clear()
        del timeline
        gc.collect()
        self.assertTrue(self.path.exists())
        del copied
        gc.collect()
        self.assertFalse(self.path.exists())

    def test_persistent_video_is_not_owned(self):
        self.path.write_bytes(b"session master")
        video = video_io.file_video(self.path, self.info)
        del video
        gc.collect()
        self.assertEqual(self.path.read_bytes(), b"session master")

    def test_encode_or_video_construction_failure_removes_intermediate(self):
        def fail(path, *args):
            path.write_bytes(b"unfinished")
            raise RuntimeError("encode failed")
        with patch.object(video_io, "write_video", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "encode failed"):
                video_io.write_temp_video((), self.info)
        self.assertFalse(self.path.exists())
        with patch.object(video_io, "file_video", side_effect=RuntimeError("wrapper failed")):
            with self.assertRaisesRegex(RuntimeError, "wrapper failed"):
                video_io.write_temp_video((), self.info)
        self.assertFalse(self.path.exists())

    def test_locked_file_removal_retried_without_deleting_live_files(self):
        video = video_io.write_temp_video((), self.info)
        other = self.root / "still-live.mkv"
        other.write_bytes(b"live video")
        with patch.object(Path, "unlink", side_effect=PermissionError("locked")):
            del video
            gc.collect()
        self.assertTrue(self.path.exists())
        self.assertIn(self.path, video_io._pending_temp_cleanup)
        video_io._retry_temp_cleanup()
        self.assertFalse(self.path.exists())
        self.assertNotIn(self.path, video_io._pending_temp_cleanup)
        self.assertTrue(other.exists())


@unittest.skipUnless(HAS_AV, "Requires PyAV")
class NativePathTests(unittest.TestCase):
    def test_managed_video_path_is_readable_by_pyav(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "intermediate.mkv"
            info = video_io.VideoInfo(64, 48, 2, Fraction(24))
            frames = np.zeros((2, 48, 64, 3), dtype=np.float32)
            with patch.object(video_io, "temp_video_path", return_value=path), \
                 patch.object(video_io, "_api", return_value=SimpleNamespace(VideoFromFile=FileVideo)):
                video = video_io.write_temp_video(iter(frames), info)
                self.assertIs(type(video.get_stream_source()), str)
                with av.open(video.get_stream_source(), mode="r") as container:
                    self.assertEqual(len(list(container.decode(video=0))), 2)
                self.assertIsNone(video_io.read_file_audio(video))
                view = video.as_trimmed()
                del video
                gc.collect()
                with av.open(view.get_stream_source(), mode="r") as container:
                    self.assertEqual(len(list(container.decode(video=0))), 2)
                del view
                gc.collect()
                self.assertFalse(path.exists())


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
