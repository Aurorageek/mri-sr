"""Audit tests for the frozen RQ1 baseline (stdlib unittest).

Run with::

    python -m unittest discover -s empirical_study/tests -v

These tests check the equations and the leakage guards directly, rather than
trusting historical reports (task section 3: "must check EXP016's actual
implementation").
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation import _lowpass_mask, degrade_through_plane, sinc_interpolate
from src.edsr import EDSR, count_parameters
from empirical_study.scripts.rq1_common import assert_g_path, g_path_for


class TestPaperDegradation(unittest.TestCase):
    def test_mask_matches_equation(self):
        n, r = 150, 2.0
        f = np.fft.fftshift(np.fft.fftfreq(n))
        fc = 1.0 / (2.0 * r)
        width = 10.0 / n
        fermi = 1.0 / (1.0 + np.exp((np.abs(f) - fc) / width))
        rect = (np.abs(f) <= fc).astype(float)
        expected = rect * fermi
        got = _lowpass_mask(n, r, "paper")
        np.testing.assert_allclose(got, expected, atol=1e-12)
        self.assertAlmostEqual(float(got[n // 2]), 1.0 / (1.0 + np.exp(-fc / width)))
        self.assertLess(float(got[n // 2 + int(0.4 * n)]), 1e-6)

    def test_paper_differs_from_gaussian_and_box(self):
        n, r = 150, 2.0
        paper = _lowpass_mask(n, r, "paper")
        gauss = _lowpass_mask(n, r, "gaussian")
        box = _lowpass_mask(n, r, "box")
        self.assertFalse(np.allclose(paper, gauss))
        self.assertFalse(np.allclose(paper, box))
        self.assertAlmostEqual(float(paper[n // 2 + 60]), 0.0, places=6)
        self.assertGreater(float(gauss[n // 2 + 60]), 0.0)

    def test_axis_metadata(self):
        vol = np.random.default_rng(0).normal(size=(8, 16, 20))
        spacing = (1.2, 0.9375, 0.9375)
        A = np.diag([1.2, 0.9375, 0.9375, 1.0])
        for axis in range(3):
            deg = degrade_through_plane(vol, axis=axis, r=2.0, spacing=spacing,
                                        affine=A, filter_name="paper")
            self.assertEqual(deg.lr.shape[axis], vol.shape[axis] // 2)
            for other in range(3):
                if other != axis:
                    self.assertEqual(deg.lr.shape[other], vol.shape[other])
            expected_sp = spacing[axis] * 2.0
            self.assertAlmostEqual(deg.lr_spacing[axis], expected_sp)
            np.testing.assert_allclose(deg.lr_affine[:, axis], np.array(A)[:, axis] * 2.0)

    def test_identity_when_r_is_one(self):
        vol = np.random.default_rng(1).normal(size=(6, 7, 8))
        deg = degrade_through_plane(vol, axis=0, r=1.0, filter_name="paper")
        np.testing.assert_array_equal(deg.lr, vol)


class TestSincInterpolation(unittest.TestCase):
    def test_original_samples_recovered_on_even_grid(self):
        for length in (74, 75):
            rng = np.random.default_rng(length)
            lr = rng.normal(size=(length, 3, 4))
            out = sinc_interpolate(lr, axis=0, r=2.0)
            np.testing.assert_allclose(out[::2], lr, atol=1e-12)

    def test_peak_alignment(self):
        for m, target in [(75, 150), (65, 130), (70, 140), (75, 151)]:
            x = np.arange(m) - (m - 1) / 2.0
            sig = np.exp(-(x ** 2) / (2 * 6.0 ** 2))
            vol = np.zeros((m, 4, 4)); vol[:, 1, 2] = sig
            out = sinc_interpolate(vol, axis=0, r=target / m, target_n=target)
            self.assertEqual(out.shape, (target, 4, 4))
            peak = int(np.argmax(out[:, 1, 2]))
            self.assertLessEqual(abs(peak - target // 2), 1, msg=f"m={m} target={target} peak={peak}")

    def test_constant_amplitude_preserved(self):
        vol = np.ones((40, 5, 5))
        out = sinc_interpolate(vol, axis=0, r=2.0, target_n=80)
        np.testing.assert_allclose(out[5:-5], 1.0, atol=1e-6)


class TestEDSR(unittest.TestCase):
    def test_shape_and_parameter_update(self):
        import torch

        model = EDSR(8, 64, 0.1, 1)
        self.assertEqual(count_parameters(model), 592065)
        x = torch.randn(2, 1, 32, 32)
        y = model(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertFalse(torch.allclose(y, x))

        before = [p.detach().clone() for p in model.parameters()]
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        opt.zero_grad()
        loss = torch.nn.functional.l1_loss(model(x), torch.zeros_like(x))
        loss.backward()
        opt.step()
        changed = any(not torch.allclose(a, b) for a, b in zip(model.parameters(), before))
        self.assertTrue(changed)


class TestLeakageGuard(unittest.TestCase):
    def test_rejects_hr_and_other_degradations(self):
        with self.assertRaises(ValueError):
            assert_g_path("data/processed/IXI002-Guys-0828-T1/IXI002-Guys-0828-T1_HR.nii.gz")
        with self.assertRaises(ValueError):
            assert_g_path("data/processed/IXI002-Guys-0828-T1/IXI002-Guys-0828-T1_sinc_r2.nii.gz")
        with self.assertRaises(ValueError):
            assert_g_path("data/processed/IXI002-Guys-0828-T1/IXI002-Guys-0828-T1_sinc_r2_gaussian.nii.gz")
        ok = g_path_for("IXI002-Guys-0828-T1")
        self.assertEqual(assert_g_path(ok), ok)


if __name__ == "__main__":
    unittest.main()
