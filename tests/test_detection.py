"""Small deterministic regression checks. Does not open the coursework video."""
import unittest

import cv2
import numpy as np
import torch

from runway.detection.classical import TraditionalDetector
from runway.detection.network import LearnedDetector
from runway.detection.surface import repeated_bars, surface_check
from runway.detection.wide_view import needs_wide_check
from runway.config import SIZE
from runway.training.dataset import masks
from runway.evaluation.metrics import prediction_masks, score, metrics


def approach(rng, slope, light, paint):
    """Create labelled close views with a dashed centre line and skid marks."""
    h, w = 540, 960
    origin = np.array([rng.uniform(408, 548), rng.uniform(137, 204)])
    y, x = np.mgrid[:h, :w]
    depth, dx = y - origin[1], x - origin[0]
    road = np.abs(dx) < depth / slope
    frame = np.full((h, w, 3), [112, 149, 109], dtype=np.float32)
    frame[depth < 0] = [203, 183, 160]
    frame[road] = [125, 130, 137]
    dashes = np.sin(np.sqrt(depth.clip(0))*2.6) > 0
    frame[road & (np.abs(dx) < depth*.03) & dashes] = 224
    for _ in range(44):
        bias = rng.uniform(-.45, .45)
        start = rng.uniform(5, 240)
        extent = (depth > start) & (depth < start + rng.uniform(35, 150))
        frame[extent & (abs(dx - depth*bias) < .012*depth)] -= rng.uniform(10, 48)
    target = []
    if paint:
        for sign in (-1, 1):
            k = slope * 1.09
            line = np.stack([origin+[sign*54, k*54], origin+[sign*600, k*600]])
            target.append(line)
            cv2.line(frame, *np.rint(line).astype(int), (light,)*3, 3)
    noisy = np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype('uint8')
    return cv2.GaussianBlur(noisy, (3, 3), .8), np.array(target).reshape(-1, 2, 2)


class DetectionTests(unittest.TestCase):
    def test_threshold_bars(self):
        strip = np.full((15, 96), 135., np.float32)
        strip[:, 45:51] = 230
        self.assertFalse(repeated_bars(strip))
        # Two touchdown markers plus the centre line must not be rejected.
        strip[:, 27:33] = strip[:, 63:69] = 230
        self.assertFalse(repeated_bars(strip))
        for x in (9, 81):
            strip[:, x:x+6] = 230
        self.assertTrue(repeated_bars(strip))

    def test_pavement(self):
        pair = [np.array([[128, 30], [32, 128]]), np.array([[172, 30], [268, 128]])]
        grass = np.full((180, 300, 3), [82, 170, 117], np.uint8)
        self.assertEqual(surface_check(grass, pair), [None, None])
        self.assertIs(surface_check(np.full_like(grass, 135), pair), pair)

    def test_wide_gate(self):
        small = [np.array([[305, 108], [281, 161]]), np.array([[325, 108], [359, 161]])]
        self.assertFalse(needs_wide_check(small, 640))
        self.assertTrue(needs_wide_check([None, small[1]], 640))

    def test_close_views(self):
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        detectors = [TraditionalDetector(), LearnedDetector()]
        rng = np.random.default_rng(892)
        counts = np.zeros((2, 4))
        for slope in (.19, .24, .33, .5):
            for light in (160, 214):
                for paint in (True, False):
                    frame, target = approach(rng, slope, light, paint)
                    scale = np.array(SIZE) / frame.shape[1::-1]
                    for j, detector in enumerate(detectors):
                        with self.subTest(method=type(detector).__name__, slope=slope, light=light, paint=paint):
                            lines = detector(frame)
                            if not paint:
                                self.assertTrue(all(line is None for line in lines))
                            else:
                                self.assertTrue(all(line is not None for line in lines))
                                predicted = prediction_masks([line*scale for line in lines])
                                counts[j] += score(predicted, masks(target*scale, thickness=1))
        for result in counts:
            self.assertGreater(metrics(result)['f1'], .90)


if __name__ == '__main__':
    unittest.main()
