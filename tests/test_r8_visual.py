import unittest

import numpy as np

from r8_visual import R8Advance, measure_r8_frame, r8_correction_stop_reason, r8_full_travel, r8_short_travel


class R8VisualTests(unittest.TestCase):
    def test_full_advance_needs_detail_unique_to_the_shifted_view(self):
        rng = np.random.default_rng(43)
        film = rng.integers(0, 255, (510, 400), dtype=np.uint8)
        previous = film[:300]
        self.assertTrue(r8_full_travel(previous, film[210:], 210, 210))
        self.assertFalse(r8_full_travel(previous, previous, 210, 210))
        periodic = np.tile(film[:210], (2, 1))[:300]
        self.assertFalse(r8_full_travel(periodic, periodic, 210, 210))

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

    def test_pale_film_requires_closed_perforation_outlines(self):
        # One complete hole and the top of the next, as in the stopped capture.
        image = np.full((300, 400, 3), 140, dtype=np.uint8)
        for y in (26, 236):
            image[y-2:y+72, 8:104] = 100
            image[y:y+70, 10:102] = 165
        self.assertEqual(measure_r8_frame(image, 150), (16, 210))
        # The brightness profile alone would also fit two horizontal scene bands.
        for y in (26, 236):
            image[y-2:y+72, :] = 100
            image[y:y+70, :] = 165
        self.assertIsNone(measure_r8_frame(image, 150))

    def test_bright_edge_patch_does_not_hide_an_isolated_full_hole(self):
        image = self.frame([162])
        image[-10:, 19:85] = 255  # Crosses the strip, too narrow for a perforation.
        self.assertEqual(measure_r8_frame(image, 150), (-93, 210))
        image[127:197, 12:100] = 0
        self.assertIsNone(measure_r8_frame(image, 150))

    def test_shape_recheck_rejects_a_missing_expected_neighbor(self):
        image = self.frame([70])
        image[-10:, 19:85] = 255
        self.assertIsNone(measure_r8_frame(image, 150))

    def test_sky_touching_unevenly_lit_perforations(self):
        image = self.frame([44, 254])
        image[79:211, 22:131] = 210  # Sky connects the upper hole to the picture.
        for center in (44, 254):
            image[center-7:center+7, 12:100] = 220
        self.assertEqual(measure_r8_frame(image, 150), (-1, 210))

    def test_damaged_hole_requires_picture_lines_aligned_with_intact_hole(self):
        image = self.frame([44])
        image[242:290, 12:100] = 240  # Only the lower part of the next hole transmits light.
        self.assertIsNone(measure_r8_frame(image, 150))
        image[42:46, 135:] = 0
        self.assertIsNone(measure_r8_frame(image, 150))
        image[252:256, 135:] = 0
        self.assertEqual(measure_r8_frame(image, 155), (-6, 210))
        self.assertEqual(measure_r8_frame(image[::-1], 150), (1, 210))
        image[:, 135:] = np.roll(image[:, 135:], 15, axis=0)
        self.assertIsNone(measure_r8_frame(image, 150))

    def test_border_sliver_requires_matching_full_hole(self):
        image = self.frame([189])  # Complete hole at rows 154..223.
        image[260:, 19:85] = 235  # Sky crosses the sampling lane.
        image[:6, 15:97] = 240
        self.assertEqual(measure_r8_frame(image, 150), (-70, 218))
        self.assertEqual(measure_r8_frame(image[::-1].copy(), 150), (70, 218))
        image[170:185, 100:131] = 215  # Bright sky joins the hole to the picture.
        self.assertEqual(measure_r8_frame(image, 150), (-70, 218))
        image[:6, 15:97] = 0
        image[:6, 5:78] = 240  # Wide enough, but laterally displaced.
        self.assertIsNone(measure_r8_frame(image, 150))

    def test_clipped_good_hole_and_obscured_neighbor_need_both_picture_lines(self):
        image = self.frame([285])  # The clean hole extends past the bottom of the gate.
        image[42:106, 12:100] = 240
        image[42:64, 12:56] = 0  # An irregular dark patch covers part of the upper hole.
        image[67:71, 135:] = 0
        self.assertIsNone(measure_r8_frame(image, 150))
        image[284:288, 135:] = 0
        self.assertEqual(measure_r8_frame(image, 152), (26, 217))
        self.assertEqual(measure_r8_frame(image[::-1], 150), (-28, 217))
        image[:, 135:] = np.roll(image[:, 135:], -13, axis=0)
        self.assertIsNone(measure_r8_frame(image, 150))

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


class R8AdvanceTests(unittest.TestCase):
    def test_estimates_pitch_from_all_steps_and_residuals(self):
        advance = R8Advance(235)
        self.assertEqual(advance.next_advance(0, 1060, [(150, 30)]), 235)
        # 235 + 41 steps transported 95% of a pitch, leaving 5% still to go.
        self.assertEqual(advance.next_advance(53, 1060, [(170, 41)]), 299)
        self.assertAlmostEqual(advance.steps_per_pitch, 276 / 0.95)

    def test_partial_advance_keeps_target_when_old_frame_is_still_nearest(self):
        advance = R8Advance(290, check_mid_advance=True)
        self.assertEqual(advance.next_advance(52, 1060, []), 151)
        self.assertEqual(advance.tracked_offset(52, 1060), 1112)  # No travel.
        self.assertEqual(advance.tracked_offset(-451, 1060), 609)
        self.assertEqual(advance.bounded_move(609 / 1060, 210), 151)
        self.assertEqual(advance.tracked_offset(59, 1060), 59)

    def test_unexpected_travel_after_small_correction_is_ambiguous(self):
        advance = R8Advance(290, check_mid_advance=True)
        advance.bounded_move(0.2, 25)
        self.assertIsNone(advance.tracked_offset(-150, 1060))

    def test_bad_sample_does_not_change_pitch(self):
        advance = R8Advance(290)
        advance.next_advance(0, 1060, [])
        advance.next_advance(-10, 1060, [(300, 200)])
        self.assertEqual(advance.steps_per_pitch, 290)


class R8TravelTests(unittest.TestCase):
    def test_only_uniquely_matching_short_move_is_identified(self):
        rng = np.random.default_rng(54)
        pitch, shift, height, width = 210, 62, 310, 410
        film = rng.integers(0, 255, (height + pitch + shift, width), dtype=np.uint8)
        previous = film[:height]
        self.assertEqual(r8_short_travel(previous, film[shift:shift+height], shift, pitch), shift)
        self.assertIsNone(r8_short_travel(previous, film[shift+pitch:], shift, pitch))
        periodic = np.tile(film[:pitch], (4, 1))
        self.assertIsNone(r8_short_travel(periodic[:height], periodic[shift:shift+height], shift, pitch))
        self.assertIsNone(r8_short_travel(previous, film[shift:shift+height], 97, pitch))

    def test_plain_sky_needs_confirming_picture_detail_elsewhere(self):
        rng = np.random.default_rng(7045)
        film = rng.integers(0, 255, (600, 410), dtype=np.uint8)
        film[62:105, 135:] = 190  # Sky across the top of the new picture.
        previous, current = film[:310], film[62:372].copy()
        self.assertEqual(r8_short_travel(previous, current, 62, 210), 62)
        # The edge still matches even after the picture is replaced.
        current[43:, 135:] = rng.integers(0, 255, current[43:, 135:].shape, dtype=np.uint8)
        self.assertIsNone(r8_short_travel(previous, current, 62, 210))
