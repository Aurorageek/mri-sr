# Learning from the Image Itself
## An Empirical Study of Self-Supervised MRI Super-Resolution

### Abstract

We assessed self-supervised MRI super-resolution under five controlled comparisons. Eight original IXI-T1 scans served as the exploratory cohort, followed by independent validation on 24 scans drawn from three acquisition centers. Relative to frozen source weights, target adaptation changed mean PSNR by +0.123 [+0.079, +0.162] (n=24) dB. Matching the training acquisition to the simulated physical profile changed PSNR by +0.250 [+0.190, +0.320] (n=24) dB without a gap and +0.494 [+0.440, +0.552] (n=24) dB with a gap. The same-grid WDSR residual-block substitution changed PSNR by +0.021 [+0.007, +0.036] (n=24) and -0.015 [-0.030, +0.001] (n=24) dB, respectively. Intervals are 95% subject-bootstrap intervals.

### Methods and primary results

The 24-person validation cohort has eight subjects per IXI center. The eight original Stage 1–3 test subjects provide the exploratory comparison. Their combined sample provides a descriptive estimate of precision and effect size.

Native right–left voxel spacing in the validation cohort was 1.200 mm to three decimals. The acquisitions scale with the native right–left pitch as prescribed by the historical protocols.

The new matrix has 432/432 completed method evaluations, 0 unresolved failures, and 0 still planned. Across the new cohort and supplement, 314 GPU fits have completed on RTX 2080 Ti, PyTorch 2.7.1+cu118, with 2.94 hours of recorded fit wall time after excluding the affected timing pairs. The protocol lock is `df9197332d33746ac8aa4fbbd4094a65abc83f41b0797e1148a6a4ff1ced61b3`.

The table gives mean raw PSNR differences in dB with 95% participant bootstrap CIs. The Holm p values refer to the ten primary contrasts in the new cohort.

| Question | PSNR contrast | Original 8 | New 24 | Combined 32 | New Holm p | New ↑/≈/↓ |
|---|---|---:|---:|---:|---:|---:|
| RQ1 | Adapted − Frozen | +0.146 [+0.120, +0.171] (n=8) | +0.123 [+0.079, +0.162] (n=24) | +0.129 [+0.095, +0.158] (n=32) | 0.0001481 | 22/0/2 |
| RQ1 | Adapted − Scratch | +0.237 [+0.202, +0.273] (n=8) | +0.171 [+0.123, +0.212] (n=24) | +0.188 [+0.150, +0.220] (n=32) | 0.0001143 | 23/0/1 |
| RQ2 | Adaptation × scale | -0.029 [-0.069, +0.020] (n=8) | +0.035 [-0.025, +0.102] (n=24) | +0.019 [-0.026, +0.071] (n=32) | 1 | 10/0/14 |
| RQ3 | Haar − L1 | -0.003 [-0.042, +0.040] (n=8) | -0.007 [-0.040, +0.025] (n=24) | -0.006 [-0.033, +0.020] (n=32) | 1 | 11/0/13 |
| RQ3 | Fourier − L1 | -0.015 [-0.055, +0.027] (n=8) | +0.007 [-0.030, +0.047] (n=24) | +0.002 [-0.028, +0.033] (n=32) | 1 | 13/0/11 |
| RQ4 | No Gap · Matched − Legacy | +0.131 [+0.086, +0.174] (n=8) | +0.250 [+0.190, +0.320] (n=24) | +0.220 [+0.170, +0.278] (n=32) | 1.192e-06 | 24/0/0 |
| RQ4 | With Gap · Matched − Legacy | +0.397 [+0.351, +0.446] (n=8) | +0.494 [+0.440, +0.552] (n=24) | +0.470 [+0.427, +0.517] (n=32) | 1.192e-06 | 24/0/0 |
| RQ4 | Matching × gap | +0.266 [+0.226, +0.303] (n=8) | +0.244 [+0.185, +0.296] (n=24) | +0.250 [+0.205, +0.289] (n=32) | 4.101e-05 | 23/0/1 |
| RQ5 | No Gap · WDSR − EDSR | +0.030 [+0.016, +0.045] (n=8) | +0.021 [+0.007, +0.036] (n=24) | +0.024 [+0.011, +0.035] (n=32) | 0.01752 | 19/0/5 |
| RQ5 | With Gap · WDSR − EDSR | -0.011 [-0.022, +0.001] (n=8) | -0.015 [-0.030, +0.001] (n=24) | -0.014 [-0.026, -0.002] (n=32) | 0.03168 | 5/0/19 |

The learning comparisons use the original subject-specific training methods and fixed budgets. The physical acquisition comparisons use known Gaussian profiles. The backbone comparison isolates a residual-block substitution on the same grid.

## RQ1 · Learning strategy

- **Adapted − Frozen.** Mean PSNR was +0.146 [+0.120, +0.171] (n=8) dB in the original cohort, +0.123 [+0.079, +0.162] (n=24) dB in the new cohort, and +0.129 [+0.095, +0.158] (n=32) dB combined. The new mean was in the same direction (-0.023 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM +0.0010 [+0.0007, +0.0013] (n=24), HFEN +0.0012 [-0.0000, +0.0024] (n=24), missing-band complex error -0.0142 [-0.0172, -0.0110] (n=24). Exploratory center estimates in dB were HH +0.181 [+0.144, +0.210] (n=8), Guys +0.162 [+0.122, +0.201] (n=8), IOP +0.027 [-0.049, +0.104] (n=8).
- **Adapted − Scratch.** Mean PSNR was +0.237 [+0.202, +0.273] (n=8) dB in the original cohort, +0.171 [+0.123, +0.212] (n=24) dB in the new cohort, and +0.188 [+0.150, +0.220] (n=32) dB combined. The new mean was in the same direction (-0.065 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM +0.0014 [+0.0011, +0.0018] (n=24), HFEN -0.0004 [-0.0015, +0.0009] (n=24), missing-band complex error -0.0221 [-0.0250, -0.0193] (n=24). Exploratory center estimates in dB were HH +0.200 [+0.163, +0.228] (n=8), Guys +0.225 [+0.175, +0.273] (n=8), IOP +0.089 [-0.015, +0.169] (n=8).

- Scratch − Sinc changed mean PSNR by +0.764 [+0.716, +0.814] (n=24) dB in the new cohort.
- Frozen − Sinc changed mean PSNR by +0.812 [+0.772, +0.855] (n=24) dB in the new cohort.

Adapted and Scratch had the same target budget and selection criterion. The source checkpoint was fixed before validation.

## RQ2 · Scale and incremental adaptation

- **Adaptation × scale.** Mean PSNR was -0.029 [-0.069, +0.020] (n=8) dB in the original cohort, +0.035 [-0.025, +0.102] (n=24) dB in the new cohort, and +0.019 [-0.026, +0.071] (n=32) dB combined. The new mean was in the opposite direction (+0.063 dB change from the original mean) and its interval spans zero. New auxiliary effects were SSIM +0.0022 [+0.0017, +0.0026] (n=24), HFEN -0.0109 [-0.0131, -0.0088] (n=24), missing-band complex error +0.0030 [-0.0024, +0.0077] (n=24). Exploratory center estimates in dB were HH -0.037 [-0.075, +0.008] (n=8), Guys -0.045 [-0.071, -0.021] (n=8), IOP +0.187 [+0.051, +0.314] (n=8).

At r=4, Adapted − Frozen was +0.158 [+0.129, +0.189] (n=24) dB in the new cohort. The interaction measures the change of the paired benefit within each person, with the original reflected working-grid treatment at r=4.

## RQ3 · Frequency-domain loss

- **Haar − L1.** Mean PSNR was -0.003 [-0.042, +0.040] (n=8) dB in the original cohort, -0.007 [-0.040, +0.025] (n=24) dB in the new cohort, and -0.006 [-0.033, +0.020] (n=32) dB combined. The new mean was in the same direction (-0.004 dB change from the original mean) and its interval spans zero. New auxiliary effects were SSIM +0.0000 [-0.0001, +0.0002] (n=24), HFEN -0.0004 [-0.0012, +0.0005] (n=24), missing-band complex error +0.0003 [-0.0009, +0.0015] (n=24). Exploratory center estimates in dB were HH -0.004 [-0.031, +0.027] (n=8), Guys +0.011 [-0.021, +0.043] (n=8), IOP -0.029 [-0.115, +0.056] (n=8).
- **Fourier − L1.** Mean PSNR was -0.015 [-0.055, +0.027] (n=8) dB in the original cohort, +0.007 [-0.030, +0.047] (n=24) dB in the new cohort, and +0.002 [-0.028, +0.033] (n=32) dB combined. The new mean was in the opposite direction (+0.022 dB change from the original mean) and its interval spans zero. New auxiliary effects were SSIM +0.0001 [-0.0000, +0.0002] (n=24), HFEN -0.0006 [-0.0014, +0.0002] (n=24), missing-band complex error -0.0009 [-0.0021, +0.0001] (n=24). Exploratory center estimates in dB were HH +0.011 [-0.010, +0.033] (n=8), Guys +0.002 [-0.029, +0.035] (n=8), IOP +0.008 [-0.096, +0.119] (n=8).

The paired spectral error uses complex coefficients above the observation cutoff. The energy ratio and its error are separate summaries. A change in amplitude alone does not establish recovery of reference structure.

## RQ4 · Acquisition-model matching

- **No Gap · Matched − Legacy.** Mean PSNR was +0.131 [+0.086, +0.174] (n=8) dB in the original cohort, +0.250 [+0.190, +0.320] (n=24) dB in the new cohort, and +0.220 [+0.170, +0.278] (n=32) dB combined. The new mean was in the same direction (+0.119 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM +0.0051 [+0.0045, +0.0057] (n=24), HFEN -0.0024 [-0.0056, +0.0005] (n=24), missing-band complex error -0.0183 [-0.0245, -0.0129] (n=24). Exploratory center estimates in dB were HH +0.206 [+0.177, +0.236] (n=8), Guys +0.137 [+0.108, +0.166] (n=8), IOP +0.407 [+0.277, +0.539] (n=8).
- **With Gap · Matched − Legacy.** Mean PSNR was +0.397 [+0.351, +0.446] (n=8) dB in the original cohort, +0.494 [+0.440, +0.552] (n=24) dB in the new cohort, and +0.470 [+0.427, +0.517] (n=32) dB combined. The new mean was in the same direction (+0.097 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM +0.0023 [+0.0018, +0.0029] (n=24), HFEN -0.0183 [-0.0199, -0.0167] (n=24), missing-band complex error -0.0106 [-0.0148, -0.0073] (n=24). Exploratory center estimates in dB were HH +0.444 [+0.392, +0.497] (n=8), Guys +0.383 [+0.355, +0.412] (n=8), IOP +0.654 [+0.578, +0.721] (n=8).
- **Matching × gap.** Mean PSNR was +0.266 [+0.226, +0.303] (n=8) dB in the original cohort, +0.244 [+0.185, +0.296] (n=24) dB in the new cohort, and +0.250 [+0.205, +0.289] (n=32) dB combined. The new mean was in the same direction (-0.022 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM -0.0028 [-0.0038, -0.0018] (n=24), HFEN -0.0160 [-0.0197, -0.0119] (n=24), missing-band complex error +0.0077 [+0.0049, +0.0107] (n=24). Exploratory center estimates in dB were HH +0.239 [+0.169, +0.302] (n=8), Guys +0.246 [+0.201, +0.292] (n=8), IOP +0.247 [+0.094, +0.374] (n=8).

| Condition | Method versus Sinc | New mean PSNR difference, 95% CI | Below Sinc |
|---|---|---:|---:|
| No Gap | Legacy | +0.514 [+0.402, +0.636] (n=24) | 0/24 |
| No Gap | Matched | +0.764 [+0.603, +0.941] (n=24) | 0/24 |
| With Gap | Legacy | -0.178 [-0.249, -0.095] (n=24) | 20/24 |
| With Gap | Matched | +0.315 [+0.215, +0.427] (n=24) | 0/24 |

The settings use a known Gaussian acquisition and fixed sample centers. The model-matching intervention changes how training pairs are generated.

## RQ5 · Backbone and efficiency

- **No Gap · WDSR − EDSR.** Mean PSNR was +0.030 [+0.016, +0.045] (n=8) dB in the original cohort, +0.021 [+0.007, +0.036] (n=24) dB in the new cohort, and +0.024 [+0.011, +0.035] (n=32) dB combined. The new mean was in the same direction (-0.009 dB change from the original mean) and its interval lies above zero. New auxiliary effects were SSIM -0.0004 [-0.0007, -0.0001] (n=24), HFEN -0.0010 [-0.0019, +0.0000] (n=24), missing-band complex error +0.0030 [+0.0006, +0.0059] (n=24). Exploratory center estimates in dB were HH +0.022 [+0.013, +0.031] (n=8), Guys +0.026 [+0.013, +0.037] (n=8), IOP +0.016 [-0.025, +0.058] (n=8).
- **With Gap · WDSR − EDSR.** Mean PSNR was -0.011 [-0.022, +0.001] (n=8) dB in the original cohort, -0.015 [-0.030, +0.001] (n=24) dB in the new cohort, and -0.014 [-0.026, -0.002] (n=32) dB combined. The new mean was in the same direction (-0.004 dB change from the original mean) and its interval spans zero. New auxiliary effects were SSIM -0.0006 [-0.0009, -0.0002] (n=24), HFEN +0.0016 [+0.0007, +0.0024] (n=24), missing-band complex error +0.0032 [+0.0013, +0.0051] (n=24). Exploratory center estimates in dB were HH -0.010 [-0.024, +0.008] (n=8), Guys -0.008 [-0.015, -0.000] (n=8), IOP -0.028 [-0.063, +0.015] (n=8).

| Cohort | Condition | Backbone | Parameters | Conv MACs/pixel | Fit s | Inference s | Fit peak MiB | Inference peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Original | no gap | EDSR | 592,065 | 590,976 | 32.26 | 1.42 | 113.00 | 152.45 |
| Original | no gap | WDSR-B inspired | 593,497 | 589,440 | 41.35 | 2.66 | 315.70 | 339.44 |
| Original | with gap | EDSR | 592,065 | 590,976 | 32.75 | 1.44 | 113.00 | 152.45 |
| Original | with gap | WDSR-B inspired | 593,497 | 589,440 | 41.52 | 2.63 | 313.15 | 338.59 |
| New | no gap | EDSR | 592,065 | 590,976 | 32.75 | 1.40 | 115.56 | 155.76 |
| New | no gap | WDSR-B inspired | 593,497 | 589,440 | 41.37 | 2.67 | 308.09 | 336.51 |
| New | with gap | EDSR | 592,065 | 590,976 | 32.65 | 1.42 | 115.56 | 154.90 |
| New | with gap | WDSR-B inspired | 593,497 | 589,440 | 41.41 | 2.67 | 307.20 | 334.77 |

Inference includes the shared Sinc step. Workstation sleep interrupted the N14 With Gap Matched fit. A checkpoint I/O error interrupted the N20 No Gap WDSR fit. Each affected fit is excluded from the fit-time comparison together with its paired arm. Completed accuracy, inference and memory measurements remain eligible. The participant table preserves the raw fit durations. The comparison applies to the same-grid residual-block substitution tested here. [Run incidents](STAGE4_PROTOCOL.md#timing-incident)

- In No Gap, new-cohort WDSR minus EDSR cost differences were +8.63 [+8.29, +8.99] (n=23) s for fitting, +1.28 [+1.25, +1.31] (n=24) s for inference and +192.53 [+192.47, +192.61] (n=24) MiB for peak fit allocation.
- In With Gap, new-cohort WDSR minus EDSR cost differences were +8.75 [+8.47, +9.05] (n=23) s for fitting, +1.26 [+1.23, +1.28] (n=24) s for inference and +191.64 [+190.22, +192.50] (n=24) MiB for peak fit allocation.

## Discussion

Adaptation improved PSNR over the frozen source in 22/24 subjects and over same-budget Scratch in 23/24. Some targets gained less from the single pretraining source. This result supports retaining both frozen and scratch controls.

The incremental adaptation benefit at r=4 exceeded its r=2 value in 10/24 subjects. Several larger positive changes shifted the mean interaction above zero, reversing the direction of the original mean. The validation interval spans zero, leaving the mean scale dependence uncertain. The exploratory site estimates were positive in IOP and negative in HH and Guys.

Both frequency losses produced small, mixed PSNR differences. The missing-band complex error intervals span zero for both loss comparisons. Larger missing-band energy alone cannot resolve whether the predicted coefficients recover reference detail.

Acquisition matching improved PSNR and above-Nyquist complex error across the full validation cohort in both Gaussian settings. The gap amplified the mean PSNR and HFEN benefits. The mean SSIM and complex-error benefits were larger without a gap. In the With Gap condition, most Legacy reconstructions fell below the Sinc PSNR, and all Matched reconstructions exceeded it.

WDSR fell below EDSR PSNR in 19/24 With Gap comparisons. The small mean With Gap PSNR difference has a percentile interval spanning zero, and the Wilcoxon test uses signed ranks. WDSR required more memory and time at both acquisition settings. Its small No Gap PSNR increase accompanied a mean decrease in SSIM and an increase in missing-band complex error. The measured trade-off supports matched EDSR as the baseline for this study.

## Source sensitivity supplement

The mean paired Adapted − Frozen PSNR differences in dB were +0.151 [+0.098, +0.196] (n=12) for Source A and +0.081 [+0.035, +0.118] (n=12) for Source B and +0.207 [+0.126, +0.273] (n=12) for Source C. The mean reduction in the within-target three-source PSNR range was +0.091 [+0.025, +0.143] (n=12) dB. Both analyses use the same targets across the fixed sources. [Source sensitivity report](SOURCE_SENSITIVITY_REPORT.md)

## Data and statistics

[Per-participant measurements](../results/stage4_subject_metrics.csv) · [Method summaries](../results/stage4_method_summary.csv) · [Paired differences](../results/stage4_paired_differences.csv) · [Statistics and p values](../results/stage4_paired_statistics.csv) · [Source sensitivity](SOURCE_SENSITIVITY_REPORT.md)

## Limitations

The sample sizes reflect a practical study budget. Uncertain small effects remain compatible with both improvement and deterioration. A small p value indicates evidence against a zero paired shift under the test assumptions. Clinical importance and equivalence were outside the prespecified analysis. The native IXI-T1 reference is anisotropic, and all acquisitions were simulated. Small center subgroups are descriptive. Real clinical slice profiles and full ECLARE performance require separate validation.

[Frozen protocol](STAGE4_PROTOCOL.md) · [Subject manifest](../results/stage4_subject_manifest.csv) · [Run matrix](../results/stage4_run_matrix.csv) · [Figure index](STAGE4_FIGURES.md)

[Stage 1–3 report archive](EMPIRICAL_STUDY_STAGE3_REPORT.md) · [Source-subject supplement](SOURCE_SENSITIVITY_REPORT.md) · [Detailed Stage 4 report](STAGE4_REPORT.md)
