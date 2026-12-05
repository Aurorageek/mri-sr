# Stage 4 figure index

All public quantitative plots use subject-level data from the Stage 4
matrix or the paired statistics. Figures use the Stage 2 palette and
export 300 DPI PNG and vector PDF. The MRI panels are local outputs.
Their attribution is the [IXI dataset](https://brain-development.org/ixi-dataset/).

| Figure file stem | Content | Data |
|---|---|---|
| `fig01_cohort` | Independent cohort and source/development counts by site | [Manifest](../results/stage4_subject_manifest.csv) |
| `fig02_primary_effects` | Original, new and combined PSNR effect estimates and 95% paired bootstrap intervals | `stage4_paired_statistics.csv` |
| `fig03_learning_and_scale` | r=2 absolute method PSNR and per-target incremental adaptation at both scales | `stage4_subject_metrics.csv` |
| `fig04_frequency_and_acquisition` | Paired frequency-loss and acquisition-matching differences for four metric scales | `stage4_paired_statistics.csv` |
| `fig05_accuracy_and_efficiency` | WDSR compared with matched EDSR at each simulated slice thickness | `stage4_subject_metrics.csv` |
| `fig06_source_sensitivity` | Source-specific adaptation effects and within-target ranges | `stage4_source_statistics.csv`, `stage4_source_ranges.csv` |
| `qualitative/fig07_with_gap_cases` | Median and lowest matching effect plus the lowest Legacy-minus-Sinc failure among the remaining cases, with ties broken by alias | Formal local reconstructions |

The qualitative panels show the central axial slice of each reference
grid, with full in-plane field of view and one common window per case
(zero to the 99th percentile of positive reference voxels in that slice).
Use the same signed difference limits, ±15% of that reference window,
for all methods in a case. The matching panels show Matched minus Legacy
PSNR. The failure panel is included only when the Legacy minus Sinc
PSNR difference is negative.

```powershell
python -m empirical_study.scripts.analyze_stage4
python -m empirical_study.scripts.figures_stage4
```

Outputs are under `empirical_study/figures/stage4/`. For batches in
progress, `--partial` produces a marked, local snapshot. A figure appears
once the metrics it requires have been evaluated.
