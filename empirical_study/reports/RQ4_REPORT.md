# RQ4 · Sensitivity to acquisition-model mismatch

Does matching the pseudo-acquisition operator to a simulated multislice
observation change self-supervised restoration? Both EDSR arms share
weights at initialization, target patches, optimizer, update count and
the observed LR-derived Sinc input. EDSR-Legacy uses the previous 3D
Rect × Fermi pseudo-blur. The matched arm uses Gaussian filtering,
centered sampling and Sinc regridding at the known physical settings.
The contrast tests the full assumed operator as a package.

For IXI027-Guys-0710-T1, coarse R spacing was
4.8000 mm in both conditions.
No Gap had 4.8000 mm thickness. With Gap
had 3.6000 mm thickness and a nominal
1.2000 mm gap. Volume and spectral comparisons
use the same native reference positions and observation hash within
each subject-condition cell.

## Absolute results

Mean ± sample SD across eight subjects per acquisition. HF denotes
frequencies above the coarse sampling Nyquist in this analysis.

### No Gap

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | R-gradient MAE ↓ | HFEN ↓ |
|---|---:|---:|---:|---:|---:|
| Sinc | 25.96 ± 2.30 | 0.7804 ± 0.0240 | 91.60 ± 46.80 | 48.25 ± 24.76 | 0.5272 ± 0.0138 |
| EDSR-Legacy | 26.33 ± 2.25 | 0.8087 ± 0.0213 | 90.60 ± 46.54 | 46.71 ± 23.99 | 0.4762 ± 0.0153 |
| EDSR-Matched | 26.46 ± 2.30 | 0.8145 ± 0.0210 | 87.72 ± 45.12 | 47.11 ± 24.29 | 0.4763 ± 0.0175 |

| Method | HF complex error ↓ | HF energy ratio | Residual cosine ↑ |
|---|---:|---:|---:|
| Sinc | 0.9919 ± 0.0019 | 0.0034 ± 0.0009 | 0.0000 ± 0.0000 |
| EDSR-Legacy | 0.9710 ± 0.0060 | 0.0169 ± 0.0045 | 0.2926 ± 0.0224 |
| EDSR-Matched | 0.9584 ± 0.0079 | 0.0366 ± 0.0074 | 0.3488 ± 0.0242 |

### With Gap

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | R-gradient MAE ↓ | HFEN ↓ |
|---|---:|---:|---:|---:|---:|
| Sinc | 26.12 ± 2.29 | 0.7920 ± 0.0230 | 89.43 ± 45.79 | 47.81 ± 24.56 | 0.5129 ± 0.0142 |
| EDSR-Legacy | 25.89 ± 2.26 | 0.8034 ± 0.0216 | 95.11 ± 48.64 | 48.11 ± 24.76 | 0.5171 ± 0.0174 |
| EDSR-Matched | 26.28 ± 2.29 | 0.8057 ± 0.0220 | 87.90 ± 45.19 | 47.05 ± 24.23 | 0.4962 ± 0.0175 |

| Method | HF complex error ↓ | HF energy ratio | Residual cosine ↑ |
|---|---:|---:|---:|
| Sinc | 0.9894 ± 0.0025 | 0.0072 ± 0.0020 | 0.0000 ± 0.0000 |
| EDSR-Legacy | 0.9657 ± 0.0054 | 0.0330 ± 0.0064 | 0.1529 ± 0.0207 |
| EDSR-Matched | 0.9564 ± 0.0076 | 0.0436 ± 0.0075 | 0.1980 ± 0.0319 |

## Paired effect of matching

| Metric | No Gap | With Gap | With Gap − No Gap |
|---|---:|---:|---:|
| PSNR (dB) | +0.131 (8/8 positive) | +0.397 (8/8 positive) | +0.266 (8/8 positive) |
| SSIM | +0.00581 (8/8 positive) | +0.00226 (8/8 positive) | -0.00355 (0/8 positive) |
| HFEN reduction | -0.00013 (3/8 positive) | +0.02089 (8/8 positive) | +0.02103 (8/8 positive) |
| HF complex error reduction | +0.01260 (8/8 positive) | +0.00930 (8/8 positive) | -0.00330 (1/8 positive) |
| Residual cosine | +0.05624 (8/8 positive) | +0.04504 (8/8 positive) | -0.01121 (1/8 positive) |

The PSNR interaction was **+0.266 dB**. This is calculated by
subtracting each subject's No Gap matching effect from their With Gap
matching effect. In With Gap, Legacy changed mean PSNR versus Sinc by
-0.236 dB and Matched by +0.161 dB.
The interaction in SSIM was -0.00355, and the interaction
in the reduction of complex error was -0.00330. These
metrics can give different answers to whether the gap magnifies
matching effects. The registry and paired tables record all participants,
sample SDs, medians and exploratory Wilcoxon p-values.

The median-nearest PSNR contrast came from IXI034-HH-1260-T1
(No Gap, +0.219 dB).
The least favorable case was IXI027-Guys-0710-T1
(No Gap, +0.033 dB). In that selected
axial crop the absolute error mean was 181.78 for Legacy and
182.55 for Matched, in original intensity units. This is a
reconstruction comparison on simulated reference data.

[Per-subject results](../results/RQ4_per_subject.csv) ·
[Paired effects and interaction](../results/RQ4_paired_comparison.csv) ·
[Model-matching figure](../figures/stage3/fig03a_model_matching_performance.pdf) ·
[Paired figure](../figures/stage3/fig03b_model_matching_paired.pdf) ·
[Protocol](STAGE3_PROTOCOL.md)
