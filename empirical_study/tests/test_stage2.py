"""Numerical, geometry, and interruption tests for the Stage 2 components."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_frequency import band_measures, residual_terms, spectrum
from empirical_study.scripts.frequency_losses import fourier_loss, haar_subbands, wavelet_loss
from empirical_study.scripts.prepare_stage2 import simulate_r4
from src.degradation import _lowpass_mask, sinc_interpolate


class TestAcquisition(unittest.TestCase):
    def test_native_grid_and_coarse_affine_even_odd_lengths(self):
        affine = np.array([[1.2, 0, .02, 10], [0, .94, 0, 20],
                           [.01, 0, .94, 30], [0, 0, 0, 1]])
        spacing = tuple(np.linalg.norm(affine[:3, :3], axis=0))
        for length in (128, 130, 150, 151):
            data = np.ones((length, 4, 3))
            out, deg, pad, *_ = simulate_r4(data, affine, spacing)
            work = length + sum(pad)
            self.assertEqual(out.shape, data.shape)
            self.assertEqual(deg.lr.shape[0], work // 4)
            np.testing.assert_allclose(deg.lr_affine[:3, 3] + pad[0] * affine[:3, 0], affine[:3, 3])
            np.testing.assert_allclose(deg.lr_affine[:3, 0], 4 * affine[:3, 0])
            dc = _lowpass_mask(work, 4, "paper")[work // 2]
            np.testing.assert_allclose(out, dc, atol=1e-12)

    def test_exact_stride_and_known_cutoff(self):
        for n in (132, 152):
            x = np.arange(n)
            low = np.cos(2 * np.pi * 5 * x / n)
            high = np.sin(2 * np.pi * 27 * x / n)
            g, deg, _, *_ = simulate_r4((low + high)[:, None, None], np.eye(4), (1., 1., 1.))
            gain = _lowpass_mask(n, 4, "paper")[n // 2 + 5]
            np.testing.assert_allclose(g[:, 0, 0], gain * low, atol=1e-12)
            np.testing.assert_allclose(g[::4], deg.lr, atol=1e-12)
            nyquist = (-1.0) ** np.arange(n // 4)
            interp = sinc_interpolate(nyquist[:, None, None], 0, 4, n)
            np.testing.assert_allclose(interp[::4, 0, 0], nyquist, atol=1e-12)


class TestLosses(unittest.TestCase):
    def test_equality_backward_and_zero_weight(self):
        rng = torch.Generator().manual_seed(4)
        target = torch.rand((2, 1, 32, 32), generator=rng)
        prediction = torch.rand(target.shape, generator=rng).requires_grad_()
        for criterion in (wavelet_loss, fourier_loss):
            self.assertEqual(criterion(target, target).item(), 0.0)
            loss = criterion(prediction, target)
            grad, = torch.autograd.grad(loss, prediction)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)
            l1 = F.l1_loss(prediction, target)
            torch.testing.assert_close(l1 + 0 * loss, l1, rtol=0, atol=0)

    def test_haar_sizes_constants_and_stripes(self):
        shape = (1, 1, 32, 32)
        bands = haar_subbands(torch.ones(shape))
        self.assertEqual([b.shape[-1] for b in bands], [16] * 3 + [8] * 3 + [4] * 4)
        self.assertTrue(all(not torch.count_nonzero(b) for b in bands[:-1]))
        torch.testing.assert_close(bands[-1], torch.full((1, 1, 4, 4), 8.0))
        stripes = ((-1.0) ** torch.arange(32)).view(1, 1, 1, 32).expand(shape)
        bands = haar_subbands(stripes)
        self.assertGreater(bands[0].abs().mean().item(), 0)
        self.assertTrue(all(not torch.count_nonzero(b) for b in bands[1:]))
        with self.assertRaises(ValueError):
            haar_subbands(torch.ones(1, 1, 31, 32))

    def test_fourier_forward_complex(self):
        pred = torch.zeros((1, 1, 8, 8))
        pred[..., 0, 1] = 1
        coefficients = np.fft.fft2(pred.numpy(), axes=(-2, -1), norm="forward")
        reference = (np.mean(abs(coefficients.real)) + np.mean(abs(coefficients.imag))) / 2
        self.assertAlmostEqual(fourier_loss(pred, torch.zeros_like(pred)).item(), reference, places=8)
        const = torch.ones_like(pred)
        self.assertAlmostEqual(fourier_loss(const, torch.zeros_like(const)).item(), 1 / 128, places=9)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cpu_gpu_agreement(self):
        x = torch.randn(2, 1, 32, 32, generator=torch.Generator().manual_seed(11))
        y = x.flip((2,))
        for criterion in (wavelet_loss, fourier_loss):
            torch.testing.assert_close(criterion(x, y), criterion(x.cuda(), y.cuda()).cpu(),
                                       rtol=1e-5, atol=1e-7)


class TestSpectrum(unittest.TestCase):
    def test_equal_energy_with_wrong_phase(self):
        x = np.arange(32)
        sig = np.cos(2 * np.pi * 7 * x / 32)[:, None, None]
        ref = spectrum(sig, np.ones(32), 1.0)
        rev = spectrum(-sig, np.ones(32), 1.0)
        measures = band_measures(ref, rev, np.fft.rfftfreq(32), 0.15, 32)
        self.assertAlmostEqual(measures["hf_energy_ratio"], 1.0)
        self.assertAlmostEqual(measures["hf_complex_error"], 2.0)
        self.assertAlmostEqual(measures["hf_real_coherence"], -1.0)
        terms = residual_terms(sig, np.zeros_like(sig), -sig, np.ones_like(sig, dtype=bool))
        self.assertAlmostEqual(terms["mse_delta_vs_sinc"], 1.5)


class TestResume(unittest.TestCase):
    def test_interruption_replays_same_training_samples(self):
        cfg = rq.load_config()
        cfg["training"].update(batch_size=2, val_every=2, log_interval=1)
        subject = rq.split_lists(cfg)["source"][0]

        class TinyDataset(torch.utils.data.Dataset):
            r_indices = [0, 1]

            def __len__(self):
                return 4

            def __getitem__(self, index):
                x = torch.full((1, 3, 3), index / 5)
                return x, x * 2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            g = root / f"x{rq.LR_GLOB_SUFFIX}"
            g.touch()
            opts = dict(subject=subject, init_checkpoint=None, max_steps=4, seed=42,
                        device=torch.device("cpu"), cfg=cfg, role="source", resumable=True)
            steps = 0

            def interrupt(pred, target):
                nonlocal steps
                steps += 1
                if steps == 3:
                    raise KeyboardInterrupt()
                return F.l1_loss(pred, target)

            with patch.multiple(rq, PROJECT_ROOT=root, STUDY_ROOT=root, g_path_for=lambda *args: g,
                                _make_datasets=lambda *args: (TinyDataset(), TinyDataset(), 1.0),
                                build_model=lambda *args: torch.nn.Conv2d(1, 1, 1),
                                _plot_run_curves=lambda *args: None):
                clean = rq.train_self_supervised(run_id="clean", **opts)
                with self.assertRaises(KeyboardInterrupt):
                    rq.train_self_supervised(run_id="retry", auxiliary_loss=interrupt, **opts)
                retry = rq.train_self_supervised(run_id="retry", auxiliary_loss=interrupt, **opts)
            self.assertEqual(clean["final_weights_sha256"], retry["final_weights_sha256"])
            self.assertEqual(clean["best_val_l1"], retry["best_val_l1"])


if __name__ == "__main__":
    unittest.main()
