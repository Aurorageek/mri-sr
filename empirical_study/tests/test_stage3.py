"""Numerical and model checks for the controlled acquisition experiments."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_stage3 import METRICS, compare
from empirical_study.scripts.run_stage3 import config_for, model_complexity
from empirical_study.scripts.prepare_stage3 import spec
from src.acquisition import SliceGrid, gaussian_slice_profile, sampled_fwhm_mm
from src.self_supervised_dataset import SMOREDataset


class TestSliceAcquisition(unittest.TestCase):
    def test_profiles_normalized_and_fwhm(self):
        for thickness in (3.6, 4.8):
            for pitch in (0.05, 0.9375, 1.2):
                psf = gaussian_slice_profile(thickness, pitch)
                np.testing.assert_allclose(psf, psf[::-1], rtol=0, atol=0)
                self.assertAlmostEqual(psf.sum(), 1.0)
                self.assertAlmostEqual(sampled_fwhm_mm(psf, pitch), thickness, delta=0.12)

    def test_constant_and_native_affine(self):
        mat = np.array([[1.2, 0, 0, 11], [0.01, .94, 0, 22], [0, 0, .94, 33], [0, 0, 0, 1.]])
        spacing = np.linalg.norm(mat[:3, 0])
        for length in (130, 150, 151):
            grid = SliceGrid(length, spacing, 4 * spacing, 4 * spacing)
            coarse = grid.acquire(np.ones((length, 3, 4)))
            np.testing.assert_allclose(coarse, 1, atol=3e-7)
            np.testing.assert_allclose(grid.interpolate(coarse), 1, atol=1e-6, rtol=0)
            lr_affine = grid.affine(mat)
            np.testing.assert_allclose(lr_affine[:3, 0], 4 * mat[:3, 0])
            np.testing.assert_allclose(lr_affine @ [0, 0, 0, 1], mat @ [grid.origin, 0, 0, 1])
            np.testing.assert_allclose(lr_affine @ [(len(grid.positions) - 1) / 2, 0, 0, 1],
                                       mat @ [(length - 1) / 2, 0, 0, 1])

    def test_pulse_and_periodic_pattern(self):
        no_gap = SliceGrid(129, 1.2, 4.8, 4.8)
        gap = SliceGrid(129, 1.2, 3.6, 4.8)
        impulse = np.zeros(129)
        impulse[64] = 1
        a, b = no_gap.acquire(impulse), gap.acquire(impulse)
        self.assertEqual(int(np.argmax(a)), len(a) // 2)
        self.assertEqual(int(np.argmax(b)), len(b) // 2)
        self.assertGreater(b.max(), a.max())
        x = np.arange(129)
        period = 24
        signal = np.cos(2 * np.pi * (x - 64) / period)
        smoothed = no_gap.acquire(signal)
        expected = np.exp(-0.5 * (2 * np.pi / period * (4.0 / np.sqrt(8 * np.log(2)))) ** 2)
        np.testing.assert_allclose(smoothed[len(smoothed) // 2], expected, atol=2e-6)
        np.testing.assert_allclose(no_gap.interpolate(smoothed)[::4], smoothed, atol=2e-7)
        self.assertTrue(np.array_equal(no_gap.positions, gap.positions))

    def test_fractional_sampling_exact_on_linear_signal(self):
        grid = SliceGrid(256, 0.9375, 3.6, 4.8)
        x = np.arange(256).astype(np.float32)
        smooth = grid.acquire(x)
        np.testing.assert_allclose(smooth[3:-3], grid.positions[3:-3], atol=3e-5)


class TestStage3Controls(unittest.TestCase):
    def test_matched_pairs_share_lr_targets_and_crop_stream(self):
        volume = np.random.default_rng(5).uniform(0.01, 1, (10, 48, 48)).astype(np.float32)
        grid = SliceGrid(48, 0.9375, 3.6, 4.8)
        with patch("src.self_supervised_dataset.load_mri",
                   return_value=SimpleNamespace(data=volume, affine=np.eye(4))) as reader:
            data = SMOREDataset("fixture_sinc_psf.nii.gz", r=4, filter_name="paper", seed=51)
            matched = SMOREDataset("fixture_sinc_psf.nii.gz", r=4, filter_name="paper", seed=51,
                                   degrade_slice=lambda x: grid.interpolate(grid.acquire(x)))
            for i in range(4):
                x, y = data[i]
                a, b = matched[i]
                torch.testing.assert_close(y, b, atol=0, rtol=0)
                self.assertFalse(torch.allclose(x, a))
            self.assertTrue(all(str(call.args[0]).endswith("_sinc_psf.nii.gz")
                                for call in reader.call_args_list))

    def test_wdsr_preserves_grid_and_parameter_budget(self):
        base = rq.load_config()
        cfg = config_for(base, spec(), "no_gap", "wdsr")
        model = rq.build_model(cfg, torch.device("cpu"))
        x = torch.randn(1, 1, 20, 19)
        y = model(x)
        self.assertEqual(y.shape, x.shape)
        y.abs().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        p1, c1 = model_complexity(base)
        p2, c2 = model_complexity(cfg)
        self.assertEqual(p1, 592065)
        self.assertLess(abs(p1 - p2) / p1, 0.01)
        self.assertLess(abs(c1 - c2) / c1, 0.01)

    def test_paired_gap_interaction_and_error_direction(self):
        data = []
        for condition, changes in (("no_gap", (0.1, 0.3)), ("with_gap", (0.3, 0.2))):
            for subject, change in zip(("a", "b"), changes):
                baseline = dict.fromkeys(METRICS, 1.0)
                data.extend([
                    {"condition": condition, "subject_id": subject, "method": "legacy", **baseline},
                    {"condition": condition, "subject_id": subject, "method": "matched",
                     **baseline, "psnr": 1 + change, "hfen": 1 - change},
                ])
        combined, individual = compare(data, [("matched", "legacy")])
        result = {(row["condition"], row["metric"]): row for row in combined}
        for metric in ("psnr", "hfen"):
            self.assertAlmostEqual(result["with_gap_minus_no_gap", metric]["mean_change"], 0.05)
            self.assertEqual(result["with_gap_minus_no_gap", metric]["positive"], 1)
        self.assertTrue(any(row["subject_id"] == "b" and row["signed_change"] < 0
                            for row in individual if row["condition"] == "with_gap_minus_no_gap"))


if __name__ == "__main__":
    unittest.main()
