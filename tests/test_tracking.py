"""用独立合成短片测试视频跟踪。直接注入检测结果，以便区分跟踪和检测问题。"""
import unittest
import cv2
import numpy as np
from runway.video.tracking import EdgeTracker, MAX_RECOVERY


def close_scene(dy=0, thickness=7, paint=True):
    # 左右外侧是白漆，靠近中央的两道深色痕迹与它们近似平行。
    image = np.full((540, 960, 3), 139, np.uint8)
    lines, skids = [], []
    for sign in (-1, 1):
        line = np.array([[480+96*sign, 130+dy], [480+452*sign, 222+dy]], float)
        skid = line+np.array([[0, 15], [0, 42]])
        if paint:
            cv2.line(image, *line.astype(int), (213,215,216), thickness, cv2.LINE_AA)
        cv2.line(image, *skid.astype(int), (73,73,78), 10, cv2.LINE_AA)
        lines.append(line)
        skids.append(skid)
    return image, lines, skids


def error(line, reference):
    v = reference[1]-reference[0]
    normal = np.array([-v[1],v[0]]) / np.linalg.norm(v)
    return np.max(np.abs((line-reference[0])@normal))


class TrackingTests(unittest.TestCase):
    def test_missing_detections_during_camera_motion(self):
        tracker = EdgeTracker()
        for i in range(MAX_RECOVERY+2):
            img, truth, _ = close_scene(i*2, thickness=13)
            found = tracker.update(img, truth if i==0 else [None,None])
            if i <= MAX_RECOVERY:
                for seg, target in zip(found,truth):
                    self.assertIsNotNone(seg)
                    self.assertLess(error(seg,target), 5.)
            else:
                self.assertEqual(found,[None,None])

    def test_changing_width(self):
        for width in (3, 7, 14, 25, 38):
            with self.subTest(width=width):
                tracker = EdgeTracker()
                for i in range(9):
                    im, truth, _ = close_scene(i*2, thickness=width)
                    output = tracker.update(im,truth if i==0 else [None,None])
                    for line, ref in zip(output,truth):
                        self.assertIsNotNone(line)
                        self.assertLess(error(line,ref),6.)

    def test_missing_paint(self):
        tracker = EdgeTracker()
        image, lines, _ = close_scene()
        tracker.update(image, lines)
        blank, _, _ = close_scene(paint=False)
        for _ in range(10):
            self.assertEqual(tracker.update(blank,[None,None]),[None,None])

    def test_ignore_skid_marks(self):
        tracker = EdgeTracker()
        image, lines, skids = close_scene(thickness=16)
        tracker.update(image, lines)
        result = tracker.update(image, skids)
        for seg, ref in zip(result,lines):
            self.assertIsNotNone(seg)
            self.assertLess(error(seg,ref), 6.)

    def test_short_fragment(self):
        tracker = EdgeTracker()
        image, lines, _ = close_scene()
        tracker.update(image, lines)
        short = [np.stack([a,a+.24*(b-a)]) for a,b in lines]
        result = tracker.update(image,short)
        for seg in result:
            self.assertGreater(np.linalg.norm(seg[1]-seg[0]), 280)

    def test_scene_cut(self):
        tracker = EdgeTracker()
        image, lines, _ = close_scene()
        tracker.update(image, lines)
        self.assertEqual(tracker.update(np.zeros_like(image),[None,None]),[None,None])
        self.assertEqual(tracker.lines,[None,None])


if __name__ == '__main__':
    unittest.main()
