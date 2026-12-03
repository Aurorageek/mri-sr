# Stage 3 · Acquisition modeling and backbone efficiency

## Findings

- **RQ4.** EDSR-Matched minus EDSR-Legacy mean paired PSNR was
  **+0.131 dB** in No Gap and **+0.397 dB** in With Gap. The
  within-subject interaction was **+0.266 dB**. Mean reductions in
  above-Nyquist complex error were +0.01260 and +0.00930, respectively.
  The corresponding SSIM interaction was -0.00355, so the incremental
  matching benefit under a gap depends on the endpoint.
- **RQ5.** WDSR-Matched minus EDSR-Matched mean paired PSNR was
  **+0.030 dB** in No Gap and **-0.011 dB** in With Gap.
  The corresponding mean fit-time savings were -9.09 s and
  -8.77 s. Positive time values denote faster WDSR.
  WDSR's small No Gap PSNR increase came with longer fitting and
  higher peak GPU memory. With Gap, the mean PSNR change was negative.

These are controlled comparisons on the Stage 1/2 test cohort. The
Gaussian PSF with known parameters tests model matching under simulated
2D multislice acquisition. The WDSR-B-inspired block is compared on
the same output grid and at closely matched parameter and MAC budgets.
The full Slice Gap and ECLARE pipelines use additional components such
as blind profile estimation and native-grid fractional upsampling.

## Outputs and limitations

Completed 54 GPU fits including six development runs, with
31.8 minutes of recorded GPU fit wall time on the RTX 2080 Ti.
There are 0 failed or interrupted attempts in the run
registry and 64 unique formal measurements. Nyquist indicates the
coarse sampling limit, and the analysis band above it can contain
aliased or leaked signal. Both energy and complex coefficient error
are reported. The anisotropic IXI reference and the deterministic
Gaussian-acquisition model limit generalization to clinical images.

[RQ4 report](RQ4_REPORT.md) · [RQ5 report](RQ5_REPORT.md) ·
[Literature audit](STAGE3_LITERATURE.md) · [Protocol](STAGE3_PROTOCOL.md) ·
[Unified measurements](../results/stage3_per_subject.csv) ·
[Spectral metrics](../results/stage3_spectral_metrics.csv) ·
[Run registry](../results/stage3_experiment_registry.csv) ·
[Figures and provenance](STAGE3_FIGURES.md) ·
[Final empirical report](EMPIRICAL_STUDY_FINAL_REPORT.md)
