# EXP-RQ1 · Effectiveness of Subject-Specific Self-Supervised Learning

## 1. Research question

How much does learning from the target MRI itself improve r = 2
through-plane super-resolution on IXI-T1?

## 2. Motivation

Subject-specific training can exploit within-scan structure. A source-trained
model may already learn much of the same restoration, so Sinc alone cannot
isolate the benefit of target adaptation. We compare Adapted directly with
Frozen starting from the exact same source checkpoint.

## 3. Experimental design

The frozen run used one source fit of 3000 steps and
2000 target steps each for Adapted and Scratch. There were
8 targets, 17 formal fits including the shared source fit, and 32
reconstructions. The configuration fingerprint is `rq1_6c0e71d80105`.
Development subjects were run first, and the protocol was frozen before
any test training. See the [freeze record](../configs/rq1_frozen.json)
and the [development results](../results/RQ1_per_subject_development.csv).

## 4. Four learning strategies

- **Sinc** interpolates the simulated target LR on the reference grid.
- **Frozen** applies the source EDSR in evaluation mode with gradients
  disabled. Weight hashes before and after inference match for all targets.
- **Adapted** starts from the same source checkpoint and adapts independently
  to each target. The initial state hashes match the corresponding Frozen models.
- **Scratch** starts from independent, seeded random weights and trains on
  the same samples as Adapted with the same target budget.

[Figure 1 · Four learning strategies](../figures/fig01_four_learning_strategies.pdf)

## 5. Dataset and subject split

- Source · IXI002-Guys-0828-T1
- Development · IXI012-HH-1211-T1, IXI013-HH-1212-T1, IXI024-Guys-0705-T1
- Test · IXI026-Guys-0696-T1, IXI027-Guys-0710-T1, IXI028-Guys-1038-T1, IXI029-Guys-0829-T1, IXI030-Guys-0708-T1, IXI031-Guys-0797-T1, IXI033-HH-1259-T1, IXI034-HH-1260-T1

The test IDs were newly downloaded and absent from the locally available
historical code and outputs. Subject selection used ascending ID and
geometry eligibility. The source is from Guy's Hospital and the test set
covers Guy's and Hammersmith. The [IXI dataset](https://brain-development.org/ixi-dataset/)
is distributed under CC BY-SA 3.0. See the [split](../configs/subject_split.yaml)
and [acquisition manifest](../results/lr_manifest.json) for source and geometry.

## 6. Implementation details

We reused the EXP016 Paper-Aligned SMORE baseline. In canonical RAS+,
acquisition simulation applies Rect × Fermi to R, decimates by two, and
returns to the original sampling grid with Fourier Sinc. The self-supervised
pseudo-targets are A–S planes from the Sinc-interpolated LR alone. Single-direction
inference uses R–A planes. Validation uses a fixed patch bank from held-out
R slices and picks the lowest internal L1 at a positive step. The EDSR has
592,065 parameters. The normalized 3D LoG error and R-gradient MAE serve as
structural proxies. Details are in the [protocol](../EXPERIMENT_PROTOCOL.md).

## 7. Quantitative results

Mean ± sample SD across 8 subjects. PSNR uses a subject-specific intensity
range, and raw MAE and gradient MAE reflect the original intensity scales.

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | R-gradient MAE ↓ | HFEN ↓ |
|---|---:|---:|---:|---:|---:|
| Sinc | 30.677 ± 2.490 | 0.9317 ± 0.0119 | 54.512 ± 28.613 | 25.551 ± 13.221 | 0.1309 ± 0.0082 |
| Frozen | 31.440 ± 2.527 | 0.9411 ± 0.0111 | 50.582 ± 26.553 | 23.016 ± 11.903 | 0.0883 ± 0.0080 |
| Adapted | 31.586 ± 2.541 | 0.9424 ± 0.0108 | 49.603 ± 26.026 | 22.538 ± 11.618 | 0.0880 ± 0.0097 |
| Scratch | 31.349 ± 2.558 | 0.9401 ± 0.0114 | 50.965 ± 26.861 | 23.349 ± 12.133 | 0.0905 ± 0.0091 |

| Paired comparison | Mean ΔPSNR (dB) | Median ΔPSNR (dB) | Mean ΔSSIM | PSNR wins | SSIM wins | PSNR dz | PSNR Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen - Sinc | +0.762 | +0.755 | +0.00936 | 8/8 | 8/8 | +14.14 | 0.0078 |
| Adapted - Frozen | +0.146 | +0.146 | +0.00134 | 8/8 | 8/8 | +3.81 | 0.0078 |
| Scratch - Sinc | +0.671 | +0.661 | +0.00842 | 8/8 | 8/8 | +7.74 | 0.0078 |
| Adapted - Scratch | +0.237 | +0.227 | +0.00228 | 8/8 | 8/8 | +4.30 | 0.0078 |
| Adapted - Sinc | +0.908 | +0.888 | +0.01070 | 8/8 | 8/8 | +12.43 | 0.0078 |

The primary contrast, Adapted minus Frozen, had a mean PSNR difference of
**+0.146 dB** and mean SSIM difference of **+0.00134**.
The PSNR differences spanned **+0.104 to +0.187 dB**.
HFEN changed by **-0.00035** on average.
It improved in 5/8 subjects and worsened in 3/8.
Wilcoxon p-values are descriptive and unadjusted.

[Figure 2 · Quantitative comparison](../figures/fig02_quantitative_comparison.pdf) ·
[Figure 3 · Subject-specific adaptation](../figures/fig03_subject_specific_adaptation.pdf) ·
[Subject metrics](../results/RQ1_per_subject.csv) · [Full summary](../results/RQ1_summary.csv) ·
[Paired statistics](../results/RQ1_paired_comparison.csv) ·
[Paired subject differences](../results/RQ1_paired_differences.csv)

## 8. Qualitative results

Figure 5 shows IXI031-Guys-0797-T1, the case nearest the median adaptation gain. Each
column uses the same physical axial location, displayed voxel proportions,
grayscale window and ROI. Error maps use one shared scale within the case.
In this crop, MAE was 24.46 for Sinc,
23.28 for Frozen, 23.07 for Adapted,
and 23.41 for Scratch, in original intensity units.

[Figure 5 · Qualitative MRI reconstruction](../figures/fig05_qualitative_reconstruction.pdf)

## 9. Convergence analysis

| Method | Median step-zero L1 | Median final-step L1 | Median best L1 | Selected steps |
|---|---:|---:|---:|---|
| Adapted | 0.007270 | 0.007206 | 0.007150 | 1000 (1), 1200 (1), 1600 (2), 1800 (2), 2000 (2) |
| Scratch | 0.094289 | 0.007483 | 0.007370 | 1000 (1), 1200 (1), 1600 (1), 1800 (2), 2000 (3) |

Adapted started with lower internal L1 on 8/8 targets and reached lower best internal L1 on 8/8. The starting difference measures the advantage of an already trained initialization. The wall-clock curves start at the target fit and exclude the separately measured shared source fit. Selected checkpoints can occur near the budget boundary, so these curves support matched-budget conclusions only.

[Figure 4 · Convergence for IXI026](../figures/fig04_convergence.pdf) ·
[All target convergence panels](../figures/convergence/) ·
[Training summary](../results/RQ1_training_summary.csv)

## 10. Computational cost

| Method | Shared source fit (s) | Target fit (s) | Inference incl. Sinc (s) | Amortized total (s) | Peak target GPU (MiB) | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Sinc | 0.00 | 0.00 | 1.256 | 1.26 | 0.0 | 0 |
| Frozen | 43.51 | 0.00 | 2.675 | 8.11 | 155.2 | 592,065 |
| Adapted | 43.51 | 30.95 | 2.727 | 39.11 | 155.2 | 592,065 |
| Scratch | 0.00 | 31.04 | 2.622 | 33.66 | 155.2 | 592,065 |

Inference includes Sinc and, for learned models, GPU reconstruction.
Target fit time includes internal validation. The source fit is shared
and reached 113.0 MiB peak allocated GPU memory. The table
amortizes it over eight targets. The per-subject CSV also includes a total
that charges the full source fit to one target and the two GPU memory peaks
for fitting and inference.
Times exclude input loading, patch-bank construction, reconstruction-file
writes, and artificial degradation. Fit timing includes in-loop logging
and writes of improved validation checkpoints.

[Figure 6 · Accuracy and efficiency](../figures/fig06_accuracy_efficiency.pdf)

## 11. Failure cases

The minimum incremental benefit occurred on **IXI029-Guys-0829-T1**.
Relative to Frozen, Adapted changed PSNR by **+0.104 dB**,
SSIM by **+0.00067**, and HFEN by **-0.00173**.
Figure 7 shows the axial crop and aligned error maps. Residuals in
both Frozen and Adapted are concentrated near high-contrast boundaries.
The whole-crop MAE was 19.62 for Frozen and
19.46 for Adapted in original intensity units.
The largest incremental PSNR gain was on **IXI030-Guys-0708-T1**, at **+0.187 dB**.
Adapted had nonpositive PSNR gain on 0/8 subjects.

[Figure 7 · Lowest adaptation benefit](../figures/fig07_failure_case.pdf)

## 12. Discussion

1. Scratch increased mean PSNR by 0.671 dB and improved 8/8 targets relative to Sinc,
   showing how the target-only fit performed.
2. Frozen increased mean PSNR by 0.762 dB and improved 8/8 targets relative to Sinc.
   The shared model transfers at the measured cost of inference.
3. Adapted increased mean PSNR by 0.146 dB and improved 8/8 targets relative to Frozen.
   The spread and win count characterize how consistent the added target
   fit was across subjects.
4. Adapted increased mean PSNR by 0.237 dB and improved 8/8 targets relative to Scratch at equal target training steps. The internal curves characterize its early
   advantage. The matched-budget experiment measures gains from source
   initialization without establishing an eventual convergence advantage.

Frozen captured 84% of the measured mean Adapted-versus-Sinc
PSNR gain. Adaptation added 30.9 seconds of target training on
average. This is the measured trade-off for recovering the remaining
0.146 dB, with weaker agreement on HFEN. The study uses no
prespecified practical threshold for that marginal gain.

## 13. Limitations

The eight tests are from the same IXI dataset and use a simulated
degradation at one scale and one direction. One source scan limits what
can be inferred about source choice. The reference is anisotropic, there
is no clinical reader study, and the Fermi transition width varies with axis
length between training and acquisition. Training data and internal
validation come from nearby slices in the same derived volume. Outcomes are
conditional on the frozen optimizer, single target seed and budget.
Paired estimates do not establish effects for other scanners or clinical
acquisitions. Final convergence and clinical structure preservation
cannot be established from these data.

## 14. Conclusion

**Adapted** had the highest mean PSNR on this cohort.
Subject-specific adaptation shifted mean PSNR by **+0.146 dB**
and mean SSIM by **+0.00134** relative to a shared frozen model.
The additional target fit time and the per-subject distribution are the
basis for judging whether the measured gain justifies adaptation.

## 15. Reproduction

Run from the repository root in the existing Python 3.11 `mri` environment.
See the [README](../README.md) and [registry](../results/RQ1_experiment_registry.csv).

```powershell
python -m empirical_study.scripts.prepare_data
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq1 --split development
python -m empirical_study.scripts.freeze_rq1
python -m empirical_study.scripts.run_rq1 --split test
python -m empirical_study.scripts.make_figures
python -m empirical_study.scripts.make_report
```
