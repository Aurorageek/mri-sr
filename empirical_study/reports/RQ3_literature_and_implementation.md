# RQ3 literature and implementation

[Zhao et al. (IEEE TMI, 2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053388/)
construct 3D SMORE's self-supervised pairs from relative high-resolution
planes and use a Rect × Fermi response for k-space degradation. This study
inherits the simplified EDSR, Sinc input, single-direction inference,
normalization and within-volume spatial L1 validation from RQ1.

[Remedios et al. (SPIE Medical Imaging, 2024), §2.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613508/#S2)
report a three-level Haar DWT with equally weighted subband L1 terms and
FFT variants with forward normalization, including L1 on real and imaginary
components. They combine each frequency loss with spatial L1. Public
paper material available for this audit gave no verified numeric loss
weights, no final-LL convention or extension mode and no exact real/imaginary
aggregation multiplier. No linked public implementation for these exact
2024 experiments was located in the paper and author project listings.

## Local component definitions

- **Haar** uses orthonormal two-tap low and high filters on each axis.
  Each stage halves both axes. Three detail bands at each of three scales
  plus final LL give ten terms. For 32×32 patches each family has size
  16×16, 8×8 or 4×4. Average the mean absolute errors of the ten bands
  with weight 1/10 each. Input dimensions are multiples of eight, so no
  boundary extension is applied. Intermediate LLs propagate and are
  excluded from the loss average.
- **Fourier** uses a full two-dimensional FFT with forward scaling by
  1/(H·W), followed by half the sum of mean absolute differences for real
  and imaginary components. The factor 1/2 is a local choice consistent
  with equal weighting of the two terms.
- **Combined objective** is spatial L1 plus a nonnegative scalar times the
  auxiliary term. All calculations use differentiable PyTorch FP32 operations.
  The shared r=2 source was trained using spatial L1 alone. Target checkpoint
  selection uses the same held-slice spatial L1 as RQ1.

Candidate coefficients are 0.05 and 0.2 for Haar, and 0.5 and 2.0 for
Fourier. The preflight records unweighted and weighted loss and output
gradient ratios on eight LR-derived patch batches per development subject.
The smaller mean best spatial validation L1 across the two development
subjects selects the coefficient. No test HR enters weight selection.

The 2024 experiments used OASIS-3 isotropic T1 references and independent
thick-slice and slice-gap simulation. This comparison keeps the IXI-T1
reference, 3D Rect × Fermi simulation and pretraining initialization fixed.
It reimplements two component definitions in a different acquisition
setting. The original numerical results and combined method are outside
this experiment's scope.

[Loss code](../scripts/frequency_losses.py) ·
[Run configuration](../configs/rq3.yaml) ·
[Numerical tests](../tests/test_stage2.py)
