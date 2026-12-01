import unittest

import numpy as np

from r8_visual import measure_r8_frame, r8_correction_stop_reason


class R8VisualTests(unittest.TestCase):
    def frame(self, centers):
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        image[:, :3] = 220  # Bright gate edge outside the lane.
        image[:, 130:] = 250  # Picture content.
        image[110:123, :30] = 255  # Edge lettering.
        for center in centers:
            image[max(0, center - 35):min(300, center + 35), 12:100] = 240
        return image

    def test_offset_and_pitch_with_clipped_perforation(self):
        for centers, offset in [([30, 240], -15), ([60, 270], 15)]:
            self.assertEqual(measure_r8_frame(self.frame(centers), 150), (offset, 210))

    def test_single_hole_gives_nearest_center(self):
        self.assertEqual(measure_r8_frame(self.frame([120]), 150), (75, 210))
        self.assertEqual(measure_r8_frame(self.frame([180]), 150), (-75, 210))

    def test_vertical_calibration_moves_target(self):
        self.assertEqual(measure_r8_frame(self.frame([45, 255]), 160), (-10, 210))

    def test_uniform_lane_and_lettering_do_not_lock(self):
        self.assertIsNone(measure_r8_frame(self.frame([]), 150))

    def test_inconsistent_spacing_does_not_lock(self):
        self.assertIsNone(measure_r8_frame(self.frame([80, 190]), 150))


class R8CorrectionTests(unittest.TestCase):
    def test_first_ten_corrections_remain_available(self):
        self.assertIsNone(r8_correction_stop_reason([(16, 3)] * 9, 16, 4.5))

    def test_slow_progress_can_finish(self):
        offsets = list(range(36, 8, -2))
        for i, offset in enumerate(offsets):
            self.assertIsNone(r8_correction_stop_reason([(x, 3) for x in offsets[:i]], offset, 4.5))

    def test_stalled_or_oscillating_film_stops(self):
        for offsets in ([14] * 10, [16, 12] * 5):
            self.assertIsNotNone(r8_correction_stop_reason([(x, 3) for x in offsets], 13, 4.5))

    def test_total_correction_limit(self):
        history = [(x, 4) for x in range(80, 20, -3)]
        self.assertIsNotNone(r8_correction_stop_reason(history, 20, 4.5))
