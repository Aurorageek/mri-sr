# Stage 3 literature and implementation audit

## SMORE · 2021

Zhao et al. distinguish 3D k-space truncation from 2D multislice
acquisition. For their 3D model, the transfer response is
$H(u;r)=\operatorname{rect}(ru)/(1+\exp[(|u|-1/(2r))/(10/L)])$.
The relatively well-resolved planes provide internal targets. Their
synthetic blur determines the transfer to through-plane inference.
RQ4's Legacy arm uses our frozen simplified EDSR and this nominal
Rect × Fermi pseudo-pair operator. Its actual input now comes from the
new multislice simulator. [SMORE paper, §II](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053388/)

## Slice Gap · 2023

Slice thickness characterizes the width of the slice sensitivity profile.
Slice spacing is the distance between sampling centers. Nominal gap is
spacing minus thickness. A slice-selection PSF describes each sample's
depth weighting, and two pulses of the same FWHM may have different
tails or side lobes. Remedios et al. convolve in-plane data by a PSF
estimated using ESPRESO and resample at the separate slice spacing.
Their experiments use SLR simulation and a WDSR-B residual backbone with
pixel shuffle, followed by two-plane inference and averaging. The
SMORE4 release notes document the switch to scratch training and WDSR.
The v4.0.1 training entry imports WDSR, receives the slice separation from
the parsed acquisition and defaults to the RF-pulse SLR kernel. Its
package metadata pins separate resize and degrade repositories. The
local Gaussian and coordinate-Sinc simulator is independently
implemented with the existing SciPy environment.
[Slice Gap paper, §2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613142/) ·
[SMORE4 release](https://gitlab.com/iacl/smore/-/tags/v4.0.1) ·
[Pinned training source](https://gitlab.com/iacl/smore/-/blob/v4.0.1/smore/train.py) ·
[Pinned dependencies](https://gitlab.com/iacl/smore/-/blob/v4.0.1/setup.py)

## Pushing the Limits · 2024

This study compares frequency and feature losses and LR regridding on
simulated thick slices with gaps. Its Fourier component applies forward
normalization, and the Haar variant averages separate subband L1 terms.
The individual changes generally produced small spatial effects.
Stage 2 moved two loss components into a different 3D setting. Stage 3
keeps spatial L1 fixed. [2024 paper, §2 and §3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613508/)

## ECLARE · 2026

ECLARE couples three pieces. ESPRESO estimates the PSF from the
anisotropic input. FOV-aware resampling models the physical sampling
geometry and allows the final grid to honor fractional scale.
The WDSR path first uses pixel shuffle by the ceiling of the requested
factor, then reduces to the fractional factor with a second resampler.
The released WDSR source uses 4× expansion, a linear bottleneck of
0.8× the base width and an interpolated skip. The WDSR-B author source
uses 6× expansion. Stage 3 follows the latter block width to match
EDSR's convolution budget with eight 64-channel blocks, while holding
the local Sinc grid and image skip constant.
The paper's ablations found interactions between components and weak
single-component gains in some settings. Its public README also describes
using a Gaussian when a relative slice thickness is supplied. [ECLARE
paper, §3.2–3.4 and §4.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12959970/) ·
[ECLARE workflow](https://github.com/sremedios/ECLARE/blob/main/eclare/eclare.py) ·
[ESPRESO source](https://github.com/sremedios/ECLARE/blob/main/eclare/espreso.py) ·
[Released WDSR model](https://github.com/sremedios/ECLARE/blob/main/eclare/models/wdsr.py)

## Local comparison

- **RQ4** is a simplified known-acquisition control inspired by Slice Gap
  and ECLARE. Its Gaussian PSF has continuous FWHM equal to the requested
  thickness. It uses center-aligned natural cubic sampling and mirror-extended
  Sinc on the native grid. The matched arm knows the simulator settings.
  This tests matching a specified simulator and includes the sampling and
  regridding operations as well as the PSF. It cannot isolate PSF shape alone
  or establish performance of blind estimation.
- **RQ5** reimplements the WDSR-B residual block with 6× expansion before
  ReLU and a linear 0.8× bottleneck followed by a 3×3 convolution. The
  project keeps the same one-channel head, tail, identity skip and residual
  scaling as EDSR, with no weight normalization in either arm. The original
  WDSR-B code uses weight normalization and pixel shuffle. The tested
  network is labeled WDSR-B-inspired. [WDSR paper](https://arxiv.org/abs/1808.08718) ·
  [WDSR-B author implementation](https://github.com/JiahuiYu/wdsr_ntire2018/blob/master/wdsr_b.py)

[Acquisition implementation](../../src/acquisition.py) ·
[Backbone implementation](../../src/wdsr.py) · [Frozen protocol](STAGE3_PROTOCOL.md)
