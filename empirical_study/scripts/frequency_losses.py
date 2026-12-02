"""Differentiable Stage 2 losses for NCHW self-supervised patches."""

import torch
from torch.nn import functional as F


def haar_subbands(x, levels=3):
    """Orthonormal Haar details at every scale followed by the final LL."""
    if x.ndim != 4 or levels < 1 or any(d % (2 ** levels) for d in x.shape[-2:]):
        raise ValueError("NCHW patch dimensions must be divisible by 2**levels")
    bands = []
    for _ in range(levels):
        a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
        c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
        top, bottom = a + b, c + d
        top_difference, bottom_difference = a - b, c - d
        bands.extend(((top_difference + bottom_difference) * 0.5,
                      (top - bottom) * 0.5,
                      (top_difference - bottom_difference) * 0.5))
        x = (top + bottom) * 0.5
    return (*bands, x)


def wavelet_loss(pred, target):
    bands = zip(haar_subbands(pred), haar_subbands(target), strict=True)
    return torch.stack([F.l1_loss(p, t) for p, t in bands]).mean()


def fourier_loss(pred, target):
    difference = torch.fft.fft2(pred, norm="forward") - torch.fft.fft2(target, norm="forward")
    return (difference.real.abs().mean() + difference.imag.abs().mean()) * 0.5


LOSSES = {"wavelet": wavelet_loss, "fourier": fourier_loss}
