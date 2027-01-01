"""Tests of the lazy VIDEO adapter, including real MP4 export when available."""

from abc import ABC, abstractmethod
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import unittest

from core import film_grain, video_io

try:
    import av
    import torch
    HAS_VIDEO = True
except ImportError:
    HAS_VIDEO = False


class VideoInput(ABC):
    @abstractmethod
    def get_components(self):
        pass

    @abstractmethod
    def as_trimmed(self, *args, **kwargs):
        pass

    @abstractmethod
    def save_to(self, path, **kwargs):
        pass


class FileVideo:
    def __init__(self, path):
        self.path = path

    def get_stream_source(self):
        return self.path

    def get_active_trim_window(self):
        return 0.0, 0.0


class LazyGrainTests(unittest.TestCase):
    def setUp(self):
        self.info = video_io.VideoInfo(64, 48, 5, Fraction(24))
        self.source = Mock()
        self.source._techzilla_info = self.info
        self.grain = film_grain._grain_video_type(VideoInput)(self.source, 0.005, 0.25, 42)

    def test_init_is_lazy_and_metadata_does_not_decode(self):
        with patch.object(video_io, "iter_frames") as decode, \
             patch.object(video_io, "write_temp_video") as materialize:
            self.assertIsInstance(self.grain, VideoInput)
            self.assertEqual(self.grain.get_dimensions(), (64, 48))
            self.assertEqual(self.grain.get_frame_rate(), Fraction(24))
            self.assertEqual(self.grain.get_frame_count(), 5)
            self.assertEqual(self.grain.get_bit_depth(), 16)
            decode.assert_not_called()
            materialize.assert_not_called()

    def test_native_save_video_calls_streaming_writer(self):
        options = {"pix_fmt": "yuv420p", "options": {"crf": "19"}, "metadata": {"prompt": {}}}
        with patch.object(video_io, "h264_export_options", return_value=options) as config, \
             patch.object(video_io, "audio_for_video", return_value=None), \
             patch.object(video_io, "write_video") as write, \
             patch.object(video_io, "write_temp_video") as materialize:
            # Matches the interaction of native SaveVideo with its VIDEO input.
            self.grain.get_dimensions()
            self.grain.save_to("out.mp4", format="mp4", codec="h264",
                               metadata={"prompt": {}}, crf=19)
            config.assert_called_once_with(self.info, bit_depth=None, crf=19,
                                           preset=None, chroma_subsampling=None,
                                           metadata={"prompt": {}})
            self.assertEqual(write.call_args.args[0], "out.mp4")
            self.assertEqual(write.call_args.args[2], self.info)
            self.assertEqual(write.call_args.kwargs, {"export": options})
            materialize.assert_not_called()

    def test_native_fallback_is_lazy_and_retained(self):
        with patch.object(video_io, "audio_for_video", return_value=None), \
             patch.object(video_io, "write_temp_video") as materialize:
            self.grain.save_to("out.webm", format="webm", codec="av1", crf=24)
            materialize.assert_called_once()
            materialize.return_value.save_to.assert_called_once_with(
                "out.webm", format="webm", codec="av1", crf=24)
            self.grain.as_trimmed(0, 1)
            self.grain.get_components()
            materialize.assert_called_once()
            materialize.return_value.as_trimmed.assert_called_once_with(0, 1)
            materialize.return_value.get_components.assert_called_once()


@unittest.skipUnless(HAS_VIDEO, "Requires PyAV and PyTorch")
class GrainExportTests(unittest.TestCase):
    def setUp(self):
        self.info = video_io.VideoInfo(64, 48, 5, Fraction(24))
        self.frames = torch.full((5, 48, 64, 3), 0.5)
        patcher = patch.object(film_grain, "_grain_device", return_value=torch.device("cpu"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_seeded_grain_matches_old_cpu_algorithm_and_restarts(self):
        source = object()
        generator = torch.Generator().manual_seed(42)
        expected = []
        for frame in self.frames:
            mono = torch.randn((48, 64, 1), generator=generator)
            chroma = torch.randn((48, 64, 3), generator=generator)
            expected.append((frame + .005 * (mono * .75 + chroma * .25)).clamp(0, 1))
        with patch.object(video_io, "iter_frames", side_effect=lambda _: iter(self.frames)):
            for _ in range(2):
                result = torch.stack(list(film_grain.grain_frames(source, self.info, .005, .25, 42)))
                torch.testing.assert_close(result, torch.stack(expected), atol=0, rtol=0)
        torch.testing.assert_close(self.frames, torch.full_like(self.frames, .5))

    def test_real_mp4_preserves_frame_count_audio_and_metadata_no_intermediate(self):
        audio = {"sample_rate": 48000, "waveform": torch.zeros(1, 2, 10000)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            master = root / "master.mkv"
            output = root / "final.mp4"
            video_io.write_video(master, iter(self.frames), self.info, audio)
            api = SimpleNamespace(VideoFromFile=FileVideo, VideoFromList=type("ListVideo", (), {}),
                                  VideoFromComponents=type("ComponentsVideo", (), {}))
            with patch.object(video_io, "_api", return_value=api), \
                 patch.object(video_io, "write_temp_video", side_effect=AssertionError("unexpected intermediate")):
                source = video_io.file_video(master, self.info)
                grain = film_grain._grain_video_type(VideoInput)(source, .05, .25, 42)
                grain.save_to(str(output), format="mp4", codec="h264", crf=0,
                              bit_depth=8, metadata={"prompt": {"test": True}})
            self.assertEqual(set(root.iterdir()), {master, output})
            with av.open(str(output)) as container:
                stream = container.streams.video[0]
                self.assertEqual(stream.codec_context.name, "h264")
                self.assertEqual(stream.average_rate, Fraction(24))
                self.assertEqual((stream.codec_context.width, stream.codec_context.height), (64, 48))
                self.assertEqual(json.loads(container.metadata["prompt"]), {"test": True})
                self.assertEqual(len(container.streams.audio), 1)
                self.assertEqual(container.streams.audio[0].codec_context.sample_rate, 48000)
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertGreater(decoded[0].to_ndarray(format="rgb24").std(), 3)
            with av.open(str(output)) as container:
                samples = sum(frame.samples for frame in container.decode(audio=0))
                self.assertLessEqual(abs(samples - 10000), 1024)

    def test_default_h264_depth_is_highest_supported_up_to_rgb16(self):
        opts = video_io.h264_export_options(self.info)
        self.assertIsNotNone(opts)
        formats = av.codec.Codec("libx264", "w").video_formats
        supported = [f.components[0].bits for f in formats
                     if f.name.startswith("yuv420p") and f.name.endswith(("p", "le"))]
        expected = max(n for n in supported if n <= 16)
        self.assertEqual(av.VideoFormat(opts["pix_fmt"]).components[0].bits, expected)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "default.mp4"
            video_io.write_video(output, iter(self.frames), self.info, export=opts)
            with av.open(str(output)) as container:
                frames = list(container.decode(video=0))
                self.assertEqual(len(frames), 5)
                self.assertEqual(frames[0].format.components[0].bits, expected)

    def test_incomplete_export_preserves_existing_destination(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "existing.mp4"
            output.write_bytes(b"previous export")
            opts = video_io.h264_export_options(self.info)
            with self.assertRaisesRegex(ValueError, "Expected 5 frames"):
                video_io.write_video(output, iter(self.frames[:1]), self.info, export=opts)
            self.assertEqual(output.read_bytes(), b"previous export")
            self.assertEqual(list(Path(directory).iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
