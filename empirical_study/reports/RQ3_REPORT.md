# RQ3 · Frequency-loss components under a common SMORE baseline

All three methods used the RQ1 r=2 spatial-L1 source checkpoint and
2,000 target updates with the same seed and patch stream per subject.
Haar and Fourier changed only the training objective. All checkpoints
were selected by spatial self-supervised validation L1.

Two development subjects, two coefficients per auxiliary term and eight
GPU fits preceded the target run. Selected weights were **Wavelet 0.05 (median output-gradient ratio 0.089), Fourier 2 (median output-gradient ratio 0.044)**.
The original 2024 paper did not give verified matching weights. This is
a component comparison under the current 3D acquisition model.

## Quantitative results

Mean ± sample SD across eight subjects.

| Method | PSNR (dB) | SSIM | HFEN | HF complex error | HF energy ratio | Target fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Spatial L1 | 31.586 ± 2.541 | 0.9424 ± 0.0108 | 0.0880 ± 0.0097 | 0.9472 ± 0.0114 | 0.0268 ± 0.0068 | 30.946 ± 2.365 |
| Wavelet | 31.582 ± 2.548 | 0.9424 ± 0.0108 | 0.0881 ± 0.0091 | 0.9461 ± 0.0119 | 0.0287 ± 0.0088 | 41.543 ± 1.093 |
| Fourier | 31.571 ± 2.560 | 0.9424 ± 0.0109 | 0.0889 ± 0.0087 | 0.9459 ± 0.0117 | 0.0293 ± 0.0085 | 34.810 ± 1.257 |

Means of paired changes and positive subject counts. For the energy
ratio, a positive change means greater energy and has no quality direction.

| Added term | ΔPSNR ↑ | ΔSSIM ↑ | HFEN reduction ↑ | HF complex error reduction ↑ | ΔHF energy ratio |
|---|---:|---:|---:|---:|---:|
| Wavelet | -0.00341 (3/8 positive) | +0.00002 (5/8 positive) | -0.00019 (2/8 positive) | +0.00105 (3/8 positive) | +0.00192 (4/8 positive) |
| Fourier | -0.01451 (3/8 positive) | -0.00002 (3/8 positive) | -0.00099 (2/8 positive) | +0.00133 (4/8 positive) | +0.00250 (4/8 positive) |

The least favorable missing-band change was IXI028-Guys-1038-T1 with
Fourier. Its complex error difference (added loss minus L1)
was **+0.00239**. The associated local
axial figure shows the same input region and error scale for all methods.
Its crop MAE was 23.75 under L1 and 23.81
under the selected auxiliary loss, in original intensity units.
Spatial and spectral data characterize the simulated reconstruction, and
cannot establish fidelity of any clinically relevant lesion.

Complex missing-band error uses the signed complex coefficients before
reduction. The high-frequency energy ratio can move toward one without
matching spatial phase. Wavelet produced more missing-band energy without reducing complex error on 1/8 subjects. Fourier produced more missing-band energy without reducing complex error on 0/8 subjects.
Observed-band error, relative energy error and the
masked residual-energy/alignment decomposition are also recorded.
The cost figure compares target-fit durations on the same RTX 2080 Ti
in separate runs. Stage 2 fit time includes periodic resume snapshots.
Median best spatial validation L1 was 0.007150 for L1,
0.007120 for Haar and 0.007188
for Fourier. These are within-volume validation losses at a common
training budget.

[Literature and implementation](RQ3_literature_and_implementation.md) ·
[Weight freeze](../configs/rq3_frozen.json) ·
[Pilot weights](../results/RQ3_development_weights.csv) ·
[Measured loss and gradient scales](../results/RQ3_development_loss_scale.csv) ·
[Spatial measurements](../results/RQ3_per_subject.csv) ·
[Paired spectral and spatial measurements](../results/RQ3_paired_spectral_and_spatial.csv) ·
[Loss comparison](../figures/stage2/fig03_frequency_loss_comparison.pdf) ·
[Convergence and compute](../figures/stage2/fig06_convergence_and_cost.pdf)
