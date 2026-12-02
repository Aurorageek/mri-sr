# Stage 2 · Scale-dependent internal learning and frequency supervision

Stage 2 completes the prespecified r=4 four-strategy matrix and r=2
frequency-loss matrix on the existing eight-subject IXI-T1 research cohort.
The core architecture remains Paper-Aligned SMORE(3D).

## RQ2 · Adaptation with less observed spatial bandwidth

At r=4 Adapted minus Frozen averaged **+0.117 dB**, positive in
**8/8**. The change in that paired gain from r=2 was **-0.029 dB**.
The least favorable r=4 gain was **+0.058 dB**. The four matched
contrasts in the RQ2 report quantify the contributions of target-only
learning, cross-subject transfer, adaptation and pretraining initialization.
The mean PSNR gain decreased with this scale change.
Mean SSIM gain was +0.00134 at r=2
and +0.00353 at r=4, increasing
in 8/8 scans. Metric choice affects the conclusion.
The design tests one increment in information loss under the current
simulator and the same studied cohort.

[RQ2 report](RQ2_REPORT.md) · [Scale figure](../figures/stage2/fig01_scale_dependent_performance.pdf) ·
[Paired adaptation figure](../figures/stage2/fig02_adaptation_across_scales.pdf)

## RQ3 · Do frequency losses recover the missing coefficients?

- **Wavelet** changed PSNR by -0.003 dB and SSIM by +0.00002. Its mean HFEN reduction was -0.00019 and mean complex error reduction was +0.00105.
- **Fourier** changed PSNR by -0.015 dB and SSIM by -0.00002. Its mean HFEN reduction was -0.00099 and mean complex error reduction was +0.00133.

Spatial L1 retained the highest mean PSNR and lowest mean HFEN. The
mean reductions in complex error from the added losses were small,
with 3/8 targets improving with Haar and
4/8 with Fourier. The added losses
raised mean missing-band energy. Across these metrics, increasing the
energy and reducing complex coefficient error gave limited spatial benefit.

The reference comparison uses an R-axis FFT on the native physical grid,
a common Tukey window and an intensity scale obtained from each subject's
r=2 LR alone. Cutoffs are approximately 0.208 cycles/mm at r=2 and 0.104
cycles/mm at r=4. The missing-band error measures coefficient mismatch
including phase, and the energy ratio indicates amplitude recovery.
Windowing and the r=4 native crop can leak power across the ideal cutoff.

The original four strategies give the following subject means. Residual
cosine measures alignment to the true HR-minus-Sinc residual inside the
RQ1 mask. Sinc's own prediction residual is zero.

| Scale | Method | HF complex error | HF energy ratio | Residual cosine to HR−Sinc |
|---:|---|---:|---:|---:|
| 2 | Sinc | 0.9964 | 0.0008 | — |
| 2 | Frozen | 0.9610 | 0.0169 | 0.4662 |
| 2 | Adapted | 0.9472 | 0.0268 | 0.4931 |
| 2 | Scratch | 0.9699 | 0.0108 | 0.4550 |
| 4 | Sinc | 0.9884 | 0.0059 | — |
| 4 | Frozen | 0.9621 | 0.0251 | 0.6706 |
| 4 | Adapted | 0.9553 | 0.0351 | 0.6662 |
| 4 | Scratch | 0.9647 | 0.0219 | 0.6731 |

Each learned strategy reduced missing-band complex error versus Sinc on
average at both scales. Even Adapted retained only a small fraction of
reference missing-band energy, and its relative complex error remained
close to one. The spectra and error maps support partial recovery
with substantial remaining attenuation and local error.

Remedios et al. found generally limited gains when evaluating individual
frequency components. This Stage 2 comparison holds source initialization
and the acquisition model fixed. It uses anisotropic IXI-T1 references and
simulated 3D Rect × Fermi degradation, while the 2024 study used isotropic
OASIS-3 references and a separate through-plane thickness and gap model.
Coefficient and boundary implementation differences also limit numerical
comparisons. [Remedios et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613508/)

[RQ3 report](RQ3_REPORT.md) · [Frequency-loss figure](../figures/stage2/fig03_frequency_loss_comparison.pdf) ·
[Spectral figure](../figures/stage2/fig04_spectral_recovery.pdf) ·
[Convergence and compute](../figures/stage2/fig06_convergence_and_cost.pdf)

## Interpretation and scope

The paired effects and controlled loss comparison are suitable as
simulation results in the course paper. The spectral profiles, residual
decomposition and selected axial crops are exploratory mechanism analyses.
The selection rules are r=4 median and minimum PSNR adaptation gain plus
the r=2 largest increase in missing-band complex error for an added loss.
Figure 5 crops are generated locally under `figures/stage2/qualitative/`.
They use matched physical coordinates, grey ranges and shared error scales.
The protocol supports no clinical safety inference or convergence claim
beyond the matched 2,000-step target budget.

Completed **43 new GPU fits**, using **25.5 minutes**
of measured fit time including internal validation and resume checkpoint
overhead on the RTX 2080 Ti with PyTorch 2.7.1+cu118. The budget counts
33 formal fits and 10 development fits.
The registry contains no failed formal runs. With the 45-fit ceiling, neither an additional r=4 loss
matrix nor r=6 was part of the completed runs.

## Reproduction and traceability

From the repository root with the same Miniconda environment and local
RQ1 checkpoints and prepared volumes:

```powershell
python -m empirical_study.scripts.prepare_stage2
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq2_scale
python -m empirical_study.scripts.run_rq3_loss
python -m empirical_study.scripts.analyze_frequency
python -m empirical_study.scripts.generate_stage2_figures
python -m empirical_study.scripts.report_stage2
```

[Protocol](STAGE2_PROTOCOL.md) · [Registry](../results/stage2_experiment_registry.csv) ·
[Frequency metrics](../results/frequency_metrics.csv) ·
[Frequency profiles](../results/frequency_profiles.csv) ·
[Figure and configuration index](STAGE2_FIGURES.md)
