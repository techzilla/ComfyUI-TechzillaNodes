from fractions import Fraction
from types import SimpleNamespace
import unittest

from core.relay import overlapping_windows, relay_frames
from core.video_io import VideoInfo

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class WindowTests(unittest.TestCase):
    def test_overlap_and_final_short_window(self):
        windows = [(a, b, list(frames)) for a, b, frames in overlapping_windows(iter(range(35)), [0, 15, 30, 34])]
        self.assertEqual(windows, [(0, 15, list(range(16))), (15, 30, list(range(15, 31))), (30, 34, list(range(30, 35)))])

    def test_single_frame(self):
        self.assertEqual(list(overlapping_windows(iter([0]), [0])), [(0, 0, [0])])

    def test_bad_frame_count(self):
        with self.assertRaises(ValueError):
            list(overlapping_windows(iter(range(4)), [0, 4]))
        with self.assertRaises(ValueError):
            list(overlapping_windows(iter(range(6)), [0, 4]))

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_shared_keyframe_emitted_only_once(self):
        import torch.nn.functional as F

        class Decoder:
            upscale_factor = 2
            latent_stride = 2
            backbone = SimpleNamespace(blocks=[None])
            def grid_rope(self, *args):
                return None
            def prepare_condition(self, *args):
                return [None]
            def decode_frame(self, lr, dtype, *args):
                return F.interpolate(lr, scale_factor=2, mode="nearest"), [None]
        info = VideoInfo(6, 4, 5, Fraction(24))
        images = torch.linspace(0, 1, 5).reshape(5, 1, 1, 1).expand(5, 4, 6, 3)
        latent = torch.zeros((1, 1, 3, 2, 3))
        result = torch.stack(list(relay_frames(Decoder(), latent, iter(images), info, [0, 3, 4], 1, torch.float32)))
        self.assertEqual(tuple(result.shape), (5, 8, 12, 3))
        torch.testing.assert_close(result, images.repeat_interleave(2, 1).repeat_interleave(2, 2))
        
if __name__ == "__main__":
    unittest.main()
