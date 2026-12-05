# RQ1 supplement · Source subject sensitivity

The same 12 frozen targets, four from each center, are paired across three fixed pretraining sources. Sinc and Scratch are common controls. The analysis estimates uncertainty by resampling targets.

| Source | Center | Frozen mean PSNR | Adapted mean PSNR | Adapted − Frozen PSNR | Adapted − Scratch PSNR | Positive adaptation pairs |
|---|---|---:|---:|---:|---:|---:|
| A | Guys | 33.891 (n=12) | 34.042 (n=12) | +0.151 [+0.098, +0.196] (n=12) | +0.183 [+0.148, +0.219] (n=12) | 11/12 |
| B | HH | 33.946 (n=12) | 34.027 (n=12) | +0.081 [+0.035, +0.118] (n=12) | +0.168 [+0.135, +0.198] (n=12) | 10/12 |
| C | IOP | 33.760 (n=12) | 33.967 (n=12) | +0.207 [+0.126, +0.273] (n=12) | +0.108 [+0.033, +0.162] (n=12) | 11/12 |

## Across-source effects within targets

| Metric | Three-source mean Adapted − Frozen | Frozen range minus Adapted range |
|---|---:|---:|
| PSNR | +0.1465 [+0.1055, +0.1829] (n=12) | +0.0906 [+0.0253, +0.1426] (n=12) |
| SSIM | +0.0012 [+0.0007, +0.0016] (n=12) | +0.0007 [+0.0004, +0.0009] (n=12) |
| HFEN | -0.0005 [-0.0018, +0.0008] (n=12) | +0.0029 [+0.0012, +0.0044] (n=12) |

Adaptation narrowed the three-source PSNR range for 11 of 12 paired targets. The range was tied for 0 and widened for 1.

A positive range reduction indicates lower dependence on the source among these three checkpoints for the same target. Extrapolation to different sources or datasets requires broader validation.

The supplemental matrix contains 50 completed additional cells (including source fits), 0 failures and 0 still planned. It references the 24 matching Source A evaluations in the main matrix.

[Participant results](../results/stage4_source_sensitivity.csv) · [Paired summaries](../results/stage4_source_statistics.csv) · [Per-target ranges](../results/stage4_source_ranges.csv)
