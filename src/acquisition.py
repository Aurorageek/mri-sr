"""Centered 1D Gaussian slice acquisition and coordinate-aware Sinc."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import convolve1d


def gaussian_slice_profile(thickness_mm, pitch_mm, truncate=4.5):
    """Sample a Gaussian whose continuous FWHM is thickness_mm."""
    if min(thickness_mm, pitch_mm, truncate) <= 0:
        raise ValueError("Slice thickness, voxel pitch and truncation must be positive")
    sigma = thickness_mm / (np.sqrt(8 * np.log(2)) * pitch_mm)
    radius = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    profile = np.exp(-0.5 * (x / sigma) ** 2)
    return profile / profile.sum()


def sampled_fwhm_mm(profile, pitch_mm):
    mid = len(profile) // 2
    return float(2 * pitch_mm * np.interp(profile[mid] * 0.5, profile[mid:][::-1],
                                         np.arange(len(profile) - mid)[::-1]))


@dataclass
class SliceGrid:
    """A center-aligned coarse grid and operators on a fixed reference axis."""

    length: int
    pitch_mm: float
    thickness_mm: float
    spacing_mm: float

    def __post_init__(self):
        if self.length < 2 or min(self.pitch_mm, self.thickness_mm, self.spacing_mm) <= 0:
            raise ValueError("Invalid physical slice grid")
        self.stride = self.spacing_mm / self.pitch_mm
        count = int(np.floor((self.length - 1) / self.stride + 1e-10)) + 1
        if count < 2:
            raise ValueError("At least two coarse slices are required")
        self.origin = ((self.length - 1) - (count - 1) * self.stride) / 2
        self.positions = self.origin + np.arange(count) * self.stride
        self.profile = gaussian_slice_profile(self.thickness_mm, self.pitch_mm)
        cubic = CubicSpline(np.arange(self.length), np.eye(self.length), axis=0, bc_type="natural")
        self.sampling_weights = cubic(self.positions).astype(np.float32)

        # Mirror extension repeats the endpoint at each half-sample boundary.
        # On the resulting even periodic grid, use the real Nyquist cosine.
        extended = 2 * count
        fine = (np.arange(self.length) - self.origin) / self.stride
        t = fine[:, None] - np.arange(extended)[None, :]
        t = (t + extended / 2) % extended - extended / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.sin(np.pi * t) / (extended * np.tan(np.pi * t / extended))
        weights[np.abs(t) < 1e-12] = 1.0
        self.sinc_weights = (weights[:, :count] + weights[:, count:][:, ::-1]).astype(np.float32)

    def acquire(self, data):
        values = np.asarray(data, dtype=np.float32)
        if values.shape[0] != self.length:
            raise ValueError("Acquisition axis differs from reference grid")
        filtered = convolve1d(values, self.profile, axis=0, mode="reflect")
        coarse = self.sampling_weights @ filtered.reshape(self.length, -1)
        return coarse.reshape((len(self.positions), *values.shape[1:]))

    def interpolate(self, coarse):
        values = np.asarray(coarse, dtype=np.float32)
        if values.shape[0] != len(self.positions):
            raise ValueError("Coarse axis size differs from acquired grid")
        fine = self.sinc_weights @ values.reshape(len(self.positions), -1)
        return fine.reshape((self.length, *values.shape[1:]))

    def affine(self, reference_affine):
        affine = reference_affine.copy()
        affine[:3, 3] += self.origin * reference_affine[:3, 0]
        affine[:3, 0] *= self.stride
        return affine
