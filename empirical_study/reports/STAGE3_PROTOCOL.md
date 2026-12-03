# Stage 3 protocol · Acquisition and backbone controls

## Cohort and experimental matrix

Use the Stage 1/2 IXI-T1 split. The smoke test uses development subject
IXI012 and all applicable arms. The eight formal subjects are the
original test cohort. Each subject supplies two simulated acquisitions
and four reconstructions per acquisition. Nominal LR spacing is four
times the native R pitch. No Gap and With Gap use thickness equal to
100% and 75% of that spacing, respectively. The spacing, affine and
sample positions are identical across the two conditions.
The nominal gap uses the FWHM convention. Gaussian tails extend across
that interval.

RQ4 compares Sinc, EDSR-Legacy and EDSR-Matched. RQ5 adds WDSR-Matched
and reuses the exact Sinc and EDSR-Matched measurements. The six
development fits and 48 formal fits are within the 60-fit budget.
The 2,000 updates, 32×32 patches, Adam, FP32 L1, seed derivation and
internal held-slice validation cadence are inherited from RQ1.
Every learned model starts from scratch. The two EDSR arms start with
identical weights. EDSR-Matched and WDSR-Matched receive the same
pseudo-pairs in the same order.

## Geometry and physical acquisition

For thickness $t$, the continuous Gaussian has
$\sigma=t/(2\sqrt{2\ln 2})$. Sample it at the relevant native pitch,
truncate at at least 4.5 standard deviations, and normalize its sum to
one. Reflect at the outer native sample boundary during filtering.
For spacing $s$ and pitch $d$, choose the largest integer coarse count
$M$ with $(M-1)s\le(N-1)d$ and sample at native coordinates
$(N-1-(M-1)s/d)/2+j\,s/d$ using a natural cubic spline. Preserve the
center of the FOV and record both voxel-support widths. The nominal
coarse support $Ms$ can differ from the native width $Nd$ due to the
integer slice count. Coarse affine origin and pitch follow the actual
centers. The Sinc interpolation evaluates mirror-extended coarse
samples at the original native coordinates and restores the reference
affine exactly. Every arm in a condition uses that same Sinc image.

The matched pseudo-acquisition uses the same physical thickness and
spacing along A in the A–S plane. Its operator uses the A pitch, which
differs from the R pitch. Legacy uses the prior dimensionless r=4
Rect × Fermi blur in A. The resulting pseudo-inputs have the same grid
as their internal targets. The contrast changes the complete local
pseudo-acquisition operator. Inference remains single-plane R–A.

## Validation, statistics and spectral endpoints

HR is accessed by the simulator, evaluation and visualization. Training
and held-slice validation use the observed LR-derived Sinc volume alone.
The development smoke test checks geometry, finite metrics and runtime.
Each RQ is locked with its development artifact, code hashes, manifest
and configuration before formal fits. Validation uses the same
selection rule in every arm. The two RQ4 arms validate on pseudo-pairs
from their respective training operators, so their internal L1 values
measure different inverse problems. RQ5 uses the same validation pairs.

Reuse the RQ1 foreground mask and intensity-range conventions for volume
metrics. For spectrum, compute windowed R-axis rFFT with Tukey alpha
0.25 and divide all volumes in a condition by the same Sinc-derived
positive 99.5th percentile. Above the **sampling Nyquist** $1/(2s)$
defines a shared analysis band. The Gaussian response lacks a hard
cutoff, and aliasing and window leakage can contribute to these
coefficients. Report complex error, energy ratio, HFEN and HR-minus-Sinc
residual alignment. The RQ4 interaction is the same subject's With Gap
matched-minus-legacy improvement minus their No Gap improvement. Positive
signed paired effects indicate better quality for both higher- and
lower-is-better metrics. Raw energy ratio has no quality direction.
Participant-level Wilcoxon p-values are descriptive and unadjusted.

Report median and least favorable PSNR cases for matching, and the least
favorable WDSR case. Axial plots use the same physical crop and window
in each case. The measurements characterize a simulated within-cohort
experiment on anisotropic references.
