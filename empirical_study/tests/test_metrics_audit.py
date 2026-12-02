"""Audit tests for PSNR / SSIM / MAE / HFEN implementations (stdlib unittest)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (  # noqa: E402
    gradient_3d_mae, hfen, mae, mse, psnr, ssim, through_plane_gradient_mae,
)
from empirical_study.scripts.eval_rq1 import evaluate_reconstruction, paired
from empirical_study.scripts.rq1_common import load_config


def _ramp():
    x = np.arange(20, dtype=float)
    return np.broadcast_to(x[:, None, None], (20, 16, 16)).copy()


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.ref = _ramp()
        self.mask = np.ones_like(self.ref, dtype=bool)

    def test_mae_and_mse_exact(self):
        test = self.ref + 3.0
        self.assertAlmostEqual(mae(self.ref, test, self.mask), 3.0)
        self.assertAlmostEqual(mse(self.ref, test, self.mask), 9.0)

    def test_psnr_definition(self):
        test = self.ref + 2.0
        data_range = self.ref[self.mask].max() - self.ref[self.mask].min()
        expected = 10 * np.log10(data_range ** 2 / 4.0)
        self.assertAlmostEqual(psnr(self.ref, test, self.mask), expected)

    def test_ssim_identical_is_one(self):
        self.assertAlmostEqual(ssim(self.ref, self.ref, self.mask), 1.0, places=6)

    def test_hfen_zero_and_sensitive(self):
        ref = self.ref.copy()
        ref[10:] += 10
        self.assertAlmostEqual(hfen(ref, ref, self.mask), 0.0, places=12)
        self.assertAlmostEqual(hfen(ref, ref * 0.5, self.mask), 0.5, places=12)
        blurred = ref.copy()
        blurred[1:-1] = 0.25 * (ref[:-2] + ref[2:]) + 0.5 * ref[1:-1]
        self.assertGreater(hfen(ref, blurred, self.mask), 0.0)

    def test_through_plane_axis(self):
        vol = np.broadcast_to(np.arange(20.0)[:, None, None], (20, 8, 8)).copy()
        mask = np.ones_like(vol, dtype=bool)
        shifted = vol + 1.0
        self.assertAlmostEqual(
            through_plane_gradient_mae(vol, shifted, mask, axis=0, spacing=1.0), 0.0)
        self.assertGreater(gradient_3d_mae(vol, 2 * vol, mask, spacing=(1, 1, 1)), 0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            psnr(self.ref, self.ref[:-1], self.mask)

    def test_rq1_metrics_include_true_mae_and_mm_gradient(self):
        mask = np.zeros_like(self.ref, dtype=bool)
        mask[2:-2, 2:-2, 2:-2] = True
        metrics = evaluate_reconstruction(
            self.ref, 2 * self.ref, mask, (2.0, 1.0, 1.0), load_config(),
        )
        self.assertAlmostEqual(metrics["mae"], 9.5)
        self.assertAlmostEqual(metrics["gradient_mae"], 0.5)

    def test_paired_wins_follow_metric_direction(self):
        values = {"sinc": 2, "frozen": 1, "adapted": 0.5, "scratch": 3}
        rows = [{"subject_id": "sample", "method": method,
                 **dict.fromkeys(("psnr", "ssim", "mae", "gradient_mae", "gradient_3d_mae", "hfen"), v)}
                for method, v in values.items()]
        summaries, _ = paired(rows)
        contrast = {row["metric"]: row for row in summaries if row["comparison"] == "Frozen - Sinc"}
        self.assertEqual(contrast["hfen"]["wins"], 1)
        self.assertEqual(contrast["psnr"]["losses"], 1)

if __name__ == "__main__":
    unittest.main()
