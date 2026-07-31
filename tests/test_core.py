from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from diverse_visual_media_2024plus.catalog import STUDIES
from diverse_visual_media_2024plus.metrics import paired_bootstrap
from diverse_visual_media_2024plus.studies.instructir import (
    CONDITION_TO_FAMILY, DETECTOR_THRESHOLDS, PROMPT_FAMILIES, degrade,
    detect_family, development_images, fit_detector_thresholds, image_statistics,
    natural_images,
)


class CatalogTests(unittest.TestCase):
    def test_single_study_is_a_2024_main_track_paper_with_public_code(self):
        self.assertEqual(len(STUDIES), 1)
        study = STUDIES["05_instructir"]
        self.assertIn("2024 main track", study["venue"])
        self.assertTrue(study["code"].startswith("https://github.com/"))
        self.assertEqual(study["doi"], "10.1007/978-3-031-72764-1_1")


class MetricTests(unittest.TestCase):
    def test_paired_bootstrap_orientation(self):
        delta, low, high = paired_bootstrap(np.zeros(8), np.ones(8), seed=2)
        self.assertEqual((delta, low, high), (1.0, 1.0, 1.0))


class DegradationTests(unittest.TestCase):
    def test_degradation_is_deterministic_for_a_fixed_seed(self):
        _, reference = natural_images(1)[0]
        first = np.asarray(degrade(reference, "gaussian_noise", 7))
        second = np.asarray(degrade(reference, "gaussian_noise", 7))
        np.testing.assert_array_equal(first, second)

    def test_low_light_reduces_luminance_and_blur_reduces_high_frequency_energy(self):
        _, reference = natural_images(1)[0]
        clean = image_statistics(reference)
        self.assertLess(image_statistics(degrade(reference, "low_light", 7))["mean_luminance"],
                        clean["mean_luminance"])
        self.assertLess(image_statistics(degrade(reference, "gaussian_blur", 7))["blur_energy"],
                        clean["blur_energy"])


class DetectorTests(unittest.TestCase):
    def test_evaluation_and_development_images_are_disjoint(self):
        evaluation = {name for name, _ in natural_images(5)}
        development = {name for name, _ in development_images()}
        self.assertEqual(evaluation & development, set())

    def test_frozen_thresholds_match_the_development_refit(self):
        fitted, _ = fit_detector_thresholds()
        for key, value in DETECTOR_THRESHOLDS.items():
            self.assertAlmostEqual(value, fitted[key], places=5)

    def test_detector_is_correct_on_every_development_unit(self):
        for index, (_, reference) in enumerate(development_images()):
            for condition, family in CONDITION_TO_FAMILY.items():
                degraded = degrade(reference, condition, 20260731 + 900 + index)
                self.assertEqual(detect_family(degraded), family, msg=condition)

    def test_detector_uses_no_reference_information(self):
        _, reference = natural_images(1)[0]
        degraded = degrade(reference, "gaussian_noise", 7)
        blank = Image.new("RGB", reference.size, (0, 0, 0))
        self.assertEqual(detect_family(degraded), detect_family(degraded.copy()))
        self.assertIn(detect_family(blank), PROMPT_FAMILIES)


if __name__ == "__main__":
    unittest.main()
