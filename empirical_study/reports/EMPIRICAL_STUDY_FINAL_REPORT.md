# Learning from the Image Itself
## An Empirical Study of Self-Supervised MRI Super-Resolution

### Abstract

Self-supervised MRI super-resolution can use the better resolved planes
of a single scan to construct internal training pairs. We studied the
conditions under which that strategy improves restoration on eight
IXI-T1 test scans. The experiments isolate learning strategy, simulated
degradation factor, frequency-domain loss, forward-model matching and
residual-block architecture. Target adaptation improved mean PSNR
by +0.146 dB over the frozen source model at
r=2 and +0.117 dB at r=4.
Haar and Fourier losses produced small, mixed changes. Under simulated
No Gap and With Gap slice acquisitions, matched versus legacy EDSR
changed mean PSNR by +0.131 and +0.397 dB, respectively.
Replacing matched EDSR residual blocks with WDSR-B-inspired blocks
changed mean PSNR by +0.030 and -0.011 dB.

### Introduction

Internal learning reduces dependence on paired external training data,
but its training and deployment distributions differ by anatomical
plane and acquisition process. SMORE makes this cross-plane relationship
explicit. Follow-up studies extended it to independently model slice
thickness and spacing, explored frequency supervision, and combined
physical profile estimation and geometry with wide-activation networks.
We test parts of these ideas in controlled comparisons with shared
subjects, output grids and evaluation. [Literature audit](STAGE3_LITERATURE.md)

### Data and methods

The reference data are IXI-T1 with native R spacing near 1.20 mm and
A/S spacing near 0.94 mm after orientation to RAS+. The fixed source,
development and eight target IDs are recorded in the split. RQ1–3 use
simulated 3D Rect × Fermi acquisition. RQ4–5 simulate physically spaced
multislice observations with two Gaussian FWHM settings on the same LR
grid. No Gap uses thickness equal to spacing, and With Gap uses three
quarters of the spacing. Methods share the native output affine.
Patches and internal validation come from the Sinc-interpolated
observation. HR is used for simulation and post-training evaluation.
Results are paired by subject. [Subject split](../configs/subject_split.yaml) ·
[Stage 2 protocol](STAGE2_PROTOCOL.md) · [Stage 3 protocol](STAGE3_PROTOCOL.md)

### Results

| Question | Controlled effect | Mean paired PSNR difference |
|---|---|---|
| RQ1 | Adapted − Frozen, r=2 | +0.146 dB |
| RQ2 | Adapted − Frozen, r=4 | +0.117 dB |
| RQ3 | Haar and Fourier versus spatial L1, r=2 | -0.003 and -0.015 dB |
| RQ4 | Matched − Legacy, No Gap and With Gap | +0.131 and +0.397 dB |
| RQ5 | WDSR − matched EDSR, No Gap and With Gap | +0.030 and -0.011 dB |

**RQ1.** Scratch improved mean PSNR over Sinc by
+0.671 dB. Frozen improved it by
+0.762 dB. Target adaptation improved over Frozen
for all eight targets at r=2 and matched-budget pretraining improved
over Scratch. This distinguishes the value of target adaptation from
the improvement already delivered by a transferred network. [RQ1 results](RQ1_REPORT.md)

**RQ2.** Mean incremental adaptation PSNR decreased by
0.029 dB, while SSIM gain
increased. A higher r changes which frequencies are available and
also changes the interpolation baseline. The paired gain and its
metric dependence are more informative than the absolute drop in
reconstruction quality across scales. [RQ2 results](RQ2_REPORT.md)

**RQ3.** Frequency-domain losses shifted mean spatial scores by small
amounts. Missing-band energy rose and complex error fell slightly on
average, with mixed participant-level changes. Amplitude alone cannot
establish correct recovery of reference detail. [RQ3 results](RQ3_REPORT.md)

**RQ4.** The PSNR interaction of matching with the presence of a gap was
+0.266 dB. This compares the contrast between both EDSR arms in one
condition to the same contrast in the other. Profile choice, sampling and
regridding move together in the matched pseudo-acquisition, so attribution
to a single operation requires a separate factorial comparison. The other
metrics and paired case examples characterize the variability. [RQ4 results](RQ4_REPORT.md)

**RQ5.** At the same number of updates, an architecture comparison should
report accuracy alongside latency and memory. Mean WDSR fit-time savings
were -9.09 s in No Gap and -8.77 s in With Gap, with positive
values favoring WDSR. Closely matched theoretical MACs do not guarantee
similar wall-clock behavior when feature-map sizes differ. Validation
curves use identical held-slice matched pairs. [RQ5 results](RQ5_REPORT.md)

### Discussion

The controlled comparisons show why acquisition, fidelity metric and
network workload matter when judging SMORE follow-ups. Internal
adaptation has a measurable marginal benefit under the 3D simulation,
but its magnitude changes with degradation and metric. A spectral prior
can change coefficients without producing similar gains in spatial
criteria. Forward matching tests a different hypothesis: whether the
cross-plane inverse problem benefits from physically appropriate
pseudo-acquisition. The architecture test further separates the
importance of the learning data from the cost of processing them.
Published Slice Gap and ECLARE improvements combine multiple components
and broader data settings. The local known-profile experiment and
same-grid architecture ablation provide narrower evidence.

### Limitations and reproducibility

The eight targets are a small, reused research cohort. The IXI reference
is anisotropic, and the simulated Gaussian lacks the full slice
selection response of an actual scanner. The above-Nyquist spectral
region is an analysis band in the presence of aliasing and leakage.
The study uses one training budget, one hardware platform and
single-direction inference. It does not establish diagnostic safety.
Stage 3 preserves prior results and records the configurations, hashes,
logs and fit checkpoints needed to inspect every new run. [Experiment
commands](../README.md) · [Stage 3 report](STAGE3_REPORT.md) ·
[Summary figure](../figures/stage3/fig06_five_research_questions.pdf)
