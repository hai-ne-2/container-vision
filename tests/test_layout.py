#!/usr/bin/env python3
"""Small deterministic tests for geometry and leakage-sensitive pilot setup."""

import unittest

import cv2
import numpy as np

from container_vision.layout import (check_digit_box, components, foreground,
                                  homography_if_reliable, normalize, projected_regions,
                                  ransac_axis, stitch)


class LayoutTests(unittest.TestCase):
    def test_projection_returns_two_lines(self):
        mask = np.zeros((80, 120), np.uint8)
        mask[8:20, 10:100] = 255
        mask[48:60, 10:100] = 255
        bands = projected_regions(mask)
        self.assertEqual(len(bands), 2)
        self.assertLessEqual(bands[0][0], 8)
        self.assertGreaterEqual(bands[1][1], 60)

    def test_foreground_polarity(self):
        light = np.full((80, 120, 3), 240, np.uint8)
        light[25:55, 20:95] = 15
        dark = 255 - light
        mask_light, polarity_light = foreground(light)
        mask_dark, polarity_dark = foreground(dark)
        self.assertEqual(polarity_light, "dark_on_light")
        self.assertEqual(polarity_dark, "light_on_dark")
        self.assertTrue(np.mean(mask_light[25:55, 20:95]) > 200)
        self.assertTrue(np.mean(mask_dark[25:55, 20:95]) > 200)

    def test_vertical_stitch_preserves_order_without_forcing_eleven(self):
        image = np.full((240, 45, 3), 255, np.uint8)
        colors = [15, 25, 35, 45, 55, 65]
        for i, color in enumerate(colors):
            image[5 + i * 38:24 + i * 38, 9:35] = color
        result = normalize(image, "L1", "vertical_upright")
        self.assertTrue(result.success, result.reason)
        self.assertEqual(result.segments, 6)
        self.assertGreater(result.image.shape[1], image.shape[1])
        self.assertLess(np.mean(result.image[:, 7:30]), np.mean(result.image[:, -30:-7]))

    def test_check_digit_frame_not_round_glyph(self):
        mask = np.zeros((55, 220), np.uint8)
        cv2.rectangle(mask, (180, 9), (203, 43), 255, 2)
        cv2.putText(mask, "8", (184, 37), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2)
        cv2.putText(mask, "O", (20, 37), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2)
        box = check_digit_box(mask, "horizontal")
        self.assertIsNotNone(box)
        self.assertGreater(box[0], 150)
        only_glyph = np.zeros_like(mask)
        cv2.putText(only_glyph, "O", (180, 37), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2)
        self.assertIsNone(check_digit_box(only_glyph, "horizontal"))
        interior_frame = np.zeros_like(mask)
        cv2.rectangle(interior_frame, (110, 9), (133, 43), 255, 2)
        cv2.putText(interior_frame, "8", (114, 37), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2)
        self.assertIsNone(check_digit_box(interior_frame, "horizontal"))

    def test_ransac_and_homography_gate(self):
        mask = np.zeros((90, 250), np.uint8)
        for i in range(8):
            x, y = 10 + 29 * i, 20 + 3 * i
            cv2.rectangle(mask, (x, y), (x + 8, y + 12), 255, -1)
        slope, inliers, total = ransac_axis(mask)
        self.assertEqual(total, 8)
        self.assertGreaterEqual(inliers, 7)
        self.assertAlmostEqual(slope, 3 / 29, delta=.02)
        blank = np.full((90, 250, 3), 255, np.uint8)
        _, used = homography_if_reliable(blank)
        self.assertFalse(used)
        panel = blank.copy()
        polygon = np.array([[8, 4], [243, 8], [236, 84], [5, 80]], np.int32)
        cv2.fillConvexPoly(panel, polygon, (15, 15, 15))
        _, used = homography_if_reliable(panel)
        self.assertTrue(used)

if __name__ == "__main__":
    unittest.main()
