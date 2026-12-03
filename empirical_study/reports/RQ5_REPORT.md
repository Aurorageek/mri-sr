# RQ5 · Accuracy and efficiency of the wide-activation backbone

The WDSR-B-inspired model replaces the two-3×3 EDSR residual blocks with
wide-activation low-rank blocks. Both arms use the same Sinc target grid,
identity image skip, matched pseudo-pairs, 2,000 updates and spatial L1.
The entire Sinc and EDSR-Matched results are reused from RQ4. The
experiment evaluates the residual-block substitution within the local
single-direction architecture.

| Backbone | Parameters | Convolution MACs per spatial output pixel |
|---|---:|---:|
| EDSR | 592,065 | 590,976 |
| WDSR-B-inspired | 593,497 | 589,440 |

MACs exclude bias, activation, transfers and I/O. Fit time includes
validation and periodic resume snapshots. Inference includes the shared
Sinc interpolation and model forward pass. GPU values represent peak
PyTorch allocated memory for the named phase.

## Measured accuracy and cost

### No Gap

| Method | PSNR (dB) ↑ | SSIM ↑ | HFEN ↓ | HF complex error ↓ |
|---|---:|---:|---:|---:|
| Sinc | 25.96 ± 2.30 | 0.7804 ± 0.0240 | 0.5272 ± 0.0138 | 0.9919 ± 0.0019 |
| EDSR-Matched | 26.46 ± 2.30 | 0.8145 ± 0.0210 | 0.4763 ± 0.0175 | 0.9584 ± 0.0079 |
| WDSR-Matched | 26.49 ± 2.29 | 0.8140 ± 0.0213 | 0.4739 ± 0.0169 | 0.9603 ± 0.0071 |

| Method | Fit (s) | Inference incl. Sinc (s) | Fit GPU peak (MiB) | Inference GPU peak (MiB) |
|---|---:|---:|---:|---:|
| Sinc | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| EDSR-Matched | 32.26 ± 0.69 | 1.42 ± 0.05 | 113.00 ± 0.00 | 152.45 ± 7.78 |
| WDSR-Matched | 41.35 ± 0.36 | 2.66 ± 0.12 | 315.70 ± 7.27 | 339.44 ± 16.54 |

### With Gap

| Method | PSNR (dB) ↑ | SSIM ↑ | HFEN ↓ | HF complex error ↓ |
|---|---:|---:|---:|---:|
| Sinc | 26.12 ± 2.29 | 0.7920 ± 0.0230 | 0.5129 ± 0.0142 | 0.9894 ± 0.0025 |
| EDSR-Matched | 26.28 ± 2.29 | 0.8057 ± 0.0220 | 0.4962 ± 0.0175 | 0.9564 ± 0.0076 |
| WDSR-Matched | 26.27 ± 2.28 | 0.8048 ± 0.0220 | 0.4975 ± 0.0173 | 0.9597 ± 0.0066 |

| Method | Fit (s) | Inference incl. Sinc (s) | Fit GPU peak (MiB) | Inference GPU peak (MiB) |
|---|---:|---:|---:|---:|
| Sinc | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| EDSR-Matched | 32.75 ± 0.88 | 1.44 ± 0.07 | 113.00 ± 0.00 | 152.45 ± 7.78 |
| WDSR-Matched | 41.52 ± 0.36 | 2.63 ± 0.12 | 313.15 ± 5.67 | 338.59 ± 18.74 |

## Paired WDSR effects

| Metric | No Gap | With Gap | With Gap − No Gap |
|---|---:|---:|---:|
| PSNR (dB) | +0.030 (8/8 positive) | -0.011 (3/8 positive) | -0.041 (0/8 positive) |
| SSIM | -0.00044 (3/8 positive) | -0.00086 (1/8 positive) | -0.00041 (2/8 positive) |
| HFEN reduction | +0.00240 (8/8 positive) | -0.00138 (2/8 positive) | -0.00378 (0/8 positive) |
| HF complex error reduction | -0.00188 (2/8 positive) | -0.00333 (1/8 positive) | -0.00145 (2/8 positive) |
| Fit time saved (s) | -9.086 (0/8 positive) | -8.771 (0/8 positive) | +0.315 (4/8 positive) |

Positive time effects mean WDSR fit faster. Approximate convolution
counts do not measure the size of the expanded intermediate activation,
GPU kernel scheduling or data movement. These hardware measurements
are specific to this network width, training batch and GPU.
WDSR was slower to fit by 9.09 s in No Gap and 8.77 s
in With Gap on average. In No Gap mean fit peak memory rose from
113.0 to 315.7 MiB. The +0.030 dB No Gap gain
and -0.011 dB With Gap change show a small, condition-dependent
accuracy effect alongside the measured runtime and memory cost.

## Matched validation curves

Entries are subject medians of best validation L1 and selected updates.

| Condition | EDSR best L1 | WDSR best L1 | EDSR step | WDSR step |
|---|---:|---:|---:|---:|
| No Gap | 0.020861 | 0.021042 | 2000 | 1900 |
| With Gap | 0.023556 | 0.023626 | 2000 | 2000 |

The least favorable WDSR PSNR case was IXI029-Guys-0829-T1
(With Gap, -0.030 dB).
The displayed crop MAE was 33.70 for EDSR-Matched
and 33.72 for WDSR-Matched in original intensity units.
Both model outputs can be inspected against the same local reference.

[Measurements](../results/RQ5_per_subject.csv) ·
[Paired results](../results/RQ5_paired_comparison.csv) ·
[Convergence and cost](../figures/stage3/fig04_backbone_efficiency.pdf) ·
[Backbone implementation](../../src/wdsr.py)
