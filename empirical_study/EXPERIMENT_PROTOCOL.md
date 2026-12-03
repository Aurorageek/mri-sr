# EXP-RQ1 protocol

Stage 2 extends this frozen baseline with the
[RQ2/RQ3 protocol](reports/STAGE2_PROTOCOL.md) on the same study cohort.
Stage 3 evaluates [model matching and backbone controls](reports/STAGE3_PROTOCOL.md)
with new Gaussian multislice acquisitions and the original split.

## Design

RQ1 asks how much target-image learning improves simulated through-plane MRI
super-resolution. Sinc provides the interpolation baseline. Frozen applies the
designated source checkpoint. Adapted reloads that same checkpoint and trains
on the target alone. Scratch starts from a subject-specific random seed and
trains on the same target samples with the same optimizer and step budget.
The unit of analysis is the subject.

## Baseline audit

The implementation reuses the EXP016 frequency response in
[src/degradation.py](../src/degradation.py). Equations (1) and (2) of
[Zhao et al., IEEE TMI 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053388/)
specify a rectangular cutoff of 1/(2r) and a Fermi transition of 10/L.
The finite Fermi response can attenuate DC. The Sinc tests check amplitude,
recovery of original samples, and alignment. Voxel 0 is preserved during
simulated decimation. Sinc is written on the reference affine, and evaluation
verifies matching geometry.

Raw IXI-T1 is canonicalized to RAS+ without an isotropic resampling step.
The R axis is degraded and restored at r = 2. On the LR-derived, interpolated
volume, the model learns from A–S slices, with synthetic blur along the
first slice axis (A). It infers on R–A slices, with R in the same tensor
position. The simplified EDSR preserves patch and plane dimensions and has
592,065 parameters. Training uses Adam and L1 only. In-plane flips match
EXP016. The study omits original multi-angle training and fusion, optional
bias-field correction, and the 2D acquisition anti-aliasing stack.
The Fermi width follows the operation's axis length, so the training
blur on A and the simulated acquisition blur on R have different
discrete transition widths.

The original HR is opened for acquisition simulation and final evaluation.
Train, validation and inference obtain intensities and the 99.5th percentile
scale from the Sinc-interpolated LR only. Every fifth R slice is held out of
training. Deterministically sampled validation patches are materialized once,
including for the step-zero check. Adjacent slices are anatomically
correlated, and Sinc mixes information across R slices. This validation
measures within-volume consistency and supplies the best positive-step L1
checkpoint. It does not measure generalization to another volume.

## Evaluation

Use one mask per subject from the HR foreground, thresholded at 1% of the
99.9th intensity percentile and eroded twice with a six-connected footprint.
PSNR and SSIM use the same foreground intensity range. SSIM averages the
3D local SSIM map with a window of 7 voxels and one additional mask erosion.
MAE uses original intensity units. Through-plane gradient MAE uses the
R-axis Sobel derivative normalized by 32 and by the R spacing from the
header, in intensity units per millimetre. HFEN is the mask-restricted
3D LoG error norm divided by the reference LoG norm, with sigma 1.5 voxels.

Report per-subject metrics, means, sample SDs, medians, four prespecified
paired contrasts and each method's paired differences from Sinc. Report raw
paired changes and within-subject standardized effect size (Cohen's dz),
with descriptive two-sided Wilcoxon tests. Interpret p-values in light of
the cohort size and exploratory multiplicity.

Report GPU fit time including validation, with shared source and per-target
training recorded separately. Report Sinc interpolation time and model
inference time with CPU/GPU synchronization. Report GPU peak allocated
memory separately for fitting and inference. The efficiency figure charges
the shared source fit once across the observed target cohort.

## Repository organization

The backup branch `backup/pre-empirical-study-20261202` retains the
pre-study history. The active workflow sits under `empirical_study/` and
reuses the existing `src/` modules. Day 1–6 and EXP001–019 remain accessible
through their historical entry points and logs. The review found no tracked
scratch file that could be removed with verified redundancy.
