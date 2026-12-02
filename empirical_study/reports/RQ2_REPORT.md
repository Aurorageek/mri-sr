# RQ2 · Learning strategies across simulated scales

RQ2 extends the frozen RQ1 cohort from r=2 to r=4. The same source,
development and eight test subjects were used. RQ1 r=2 metrics and
reconstruction hashes were reused. The r=4 run trained a new source for
3,000 updates and adapted or trained from scratch for 2,000 updates per
target. A four-method run on IXI012 preceded the configuration lock.

## Geometry and controls

IXI reference spacing is about 1.2 mm along R and 0.9375 mm along A/S.
At r=4, coarse R sampling is about 4.8 mm. Working volumes of 132 or 152
voxels along R gave 33 or 38 coarse samples. The reflected margins were
cropped after Sinc and the original reference affine was restored. The
r=2 and r=4 comparison includes this documented boundary difference.
The optimizer, network, regularization, slice validation and evaluation
region were inherited from RQ1. No target reference guided selection.
The same eight targets previously participated in RQ1, so the comparison
is a within-cohort extension.

## r=4 results

Mean ± sample SD across eight subjects.

| Method | PSNR (dB) | SSIM | MAE (a.u.) | R-gradient MAE | HFEN | Target fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Sinc | 23.946 ± 2.233 | 0.7621 ± 0.0265 | 134.868 ± 70.139 | 47.871 ± 24.524 | 0.5240 ± 0.0125 | 0.000 ± 0.000 |
| Frozen | 25.371 ± 2.256 | 0.8034 ± 0.0233 | 111.284 ± 58.240 | 45.819 ± 23.549 | 0.4477 ± 0.0132 | 0.000 ± 0.000 |
| Adapted | 25.489 ± 2.233 | 0.8070 ± 0.0225 | 109.473 ± 57.084 | 45.433 ± 23.336 | 0.4388 ± 0.0134 | 31.696 ± 1.996 |
| Scratch | 25.431 ± 2.236 | 0.8047 ± 0.0231 | 110.484 ± 58.005 | 45.839 ± 23.533 | 0.4468 ± 0.0126 | 31.137 ± 3.294 |

## r=2 reference comparison

| Method | PSNR (dB) | SSIM | MAE (a.u.) | R-gradient MAE | HFEN | Target fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Sinc | 30.677 ± 2.490 | 0.9317 ± 0.0119 | 54.512 ± 28.613 | 25.551 ± 13.221 | 0.1309 ± 0.0082 | 0.000 ± 0.000 |
| Frozen | 31.440 ± 2.527 | 0.9411 ± 0.0111 | 50.582 ± 26.553 | 23.016 ± 11.903 | 0.0883 ± 0.0080 | 0.000 ± 0.000 |
| Adapted | 31.586 ± 2.541 | 0.9424 ± 0.0108 | 49.603 ± 26.026 | 22.538 ± 11.618 | 0.0880 ± 0.0097 | 30.946 ± 2.365 |
| Scratch | 31.349 ± 2.558 | 0.9401 ± 0.0114 | 50.965 ± 26.861 | 23.349 ± 12.133 | 0.0905 ± 0.0091 | 31.036 ± 1.581 |

## Wall-clock cost

The shared L1 source is fitted once per scale. The mean ± SD table repeats
the applicable source cost for Frozen and Adapted. Inference includes Sinc.

**r=2**

| Method | Shared source fit (s) | Target fit (s) | Inference incl. Sinc (s) |
|---|---:|---:|---:|
| Sinc | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.256 ± 0.073 |
| Frozen | 43.510 ± 0.000 | 0.000 ± 0.000 | 2.675 ± 0.095 |
| Adapted | 43.510 ± 0.000 | 30.946 ± 2.365 | 2.727 ± 0.099 |
| Scratch | 0.000 ± 0.000 | 31.036 ± 1.581 | 2.622 ± 0.047 |

**r=4**

| Method | Shared source fit (s) | Target fit (s) | Inference incl. Sinc (s) |
|---|---:|---:|---:|
| Sinc | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.027 ± 0.116 |
| Frozen | 49.260 ± 0.000 | 0.000 ± 0.000 | 2.523 ± 0.202 |
| Adapted | 49.260 ± 0.000 | 31.696 ± 1.996 | 2.368 ± 0.152 |
| Scratch | 0.000 ± 0.000 | 31.137 ± 3.294 | 2.394 ± 0.149 |

## Paired comparison

| Paired PSNR gain (dB) | r=2 | r=4 | r=4 minus r=2 |
|---|---:|---:|---:|
| Scratch − Sinc | +0.671 (8/8 positive) | +1.486 (8/8 positive) | +0.814 (8/8 positive) |
| Frozen − Sinc | +0.762 (8/8 positive) | +1.426 (8/8 positive) | +0.663 (8/8 positive) |
| Adapted − Frozen | +0.146 (8/8 positive) | +0.117 (8/8 positive) | -0.029 (2/8 positive) |
| Adapted − Scratch | +0.237 (8/8 positive) | +0.057 (6/8 positive) | -0.179 (0/8 positive) |

Primary contrast mean change in PSNR gain is **-0.029 dB**.
The marginal adaptation gain fell on average in this experiment. A larger simulated scale also changes passive
interpolation quality and the learned degradation. This is a paired
within-cohort result at two scales. It cannot establish a general monotonic
relationship between missing bandwidth and the value of internal learning.
Individual gain increased for IXI026, IXI029 and
decreased for IXI027, IXI028, IXI030, IXI031, IXI033, IXI034.
SSIM gives a different picture. Mean incremental SSIM changed from
+0.00134 to +0.00353,
with a larger SSIM gain in 8/8 subjects.
Mean added HFEN reduction rose from +0.00035
to +0.00884, with a larger
reduction in 8/8 subjects. HFEN is a LoG-based
spatial error. The complex-band analysis separately checks coefficient alignment.

The r=4 case closest to median adaptation benefit is IXI029-Guys-0829-T1.
The lowest-gain case is IXI034-HH-1260-T1 at +0.058 dB.
Their axial figures show matched physical coordinates, crops and error
scales. In the minimum-gain crop, MAE was 158.51 for Frozen
and 157.28 for Adapted in original intensity units.
Band-like errors along high-contrast boundaries remain visible.
Use the complex spectral comparison to judge whether added
energy in this cohort approaches the reference in phase and magnitude.

Positive paired values denote improvement for all metrics. The CSVs
include medians, SDs, extrema, wins and standardized paired effects.
Wilcoxon results are unadjusted and exploratory across multiple metrics.

[Scale plot](../figures/stage2/fig01_scale_dependent_performance.pdf) ·
[Paired adaptation plot](../figures/stage2/fig02_adaptation_across_scales.pdf) ·
[Measurements](../results/RQ2_per_subject.csv) ·
[Paired results](../results/RQ2_paired_comparison.csv) ·
[Individual gains](../results/RQ2_paired_differences.csv) ·
[Acquisition geometry](../results/rq2_r4_acquisition.json) ·
[Configuration lock](../configs/rq2_frozen.json)
