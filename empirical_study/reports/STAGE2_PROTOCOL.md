# Stage 2 protocol

- **RQ2** extends the existing RQ1 cohort to exact simulated r=4.
  The source uses the same 3,000-update L1 budget. Adapted and Scratch
  each use the inherited 2,000-update target budget. The first development
  subject completes all four methods before the new configuration is
  frozen. All eight formal subjects are reused from RQ1 by ID.
- **RQ3** evaluates frequency losses at r=2 with the original RQ1 source
  checkpoint and same initialization, target patch order, optimizer,
  fit budget and selection criterion as the existing Adapted baseline.
  Two weights per loss and two development subjects use eight fits.
- Planned budget is 33 formal and 10 development fits. The mandatory
  matrix and spectral analysis take precedence over optional experiments.

## Acquisition and evaluation

IXI canonical grids have approximately 1.2 mm R spacing and 0.9375 mm
A/S spacing. For r=4 the native R length can be 2 modulo 4. The simulator
reflects a one-voxel margin on each end in that case. The affine is
translated on the working grid, Rect × Fermi filters that grid, and
coarse LR samples are taken at integer stride four. Sinc zero padding
returns to the working grid, and the padding is then cropped while
restoring the original affine. The coarse R spacing is about 4.8 mm.
The response includes the cutoff bin where present, with the real Sinc
Nyquist reconstruction inherited from RQ1. Reflected margins are an r=4
boundary convention and potential secondary influence on the comparison.

The same RQ1 reference, foreground mask and metric functions are reused.
Only interpolated LR feeds fits, internal validation and inference. HR
is accessed during acquisition simulation and after the relevant fit
configuration is frozen for final evaluation and display.

## Traceability

Stage 2 uses separate run IDs, acquisition files, configuration locks and
output tables. Batch reruns verify configuration, LR and checkpoint hashes.
Each new fit saves progress at validation boundaries. A resume restores
optimizer and weights and replays the seeded patch stream up to the
durable step. RQ1 artifacts remain the original versions.
