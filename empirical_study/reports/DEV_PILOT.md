# RQ1 development pilot

The shared source fit used IXI002 and 3,000 updates. Development tested
all four methods on IXI012, IXI013 and IXI024. The single-subject smoke
test used IXI012 before running the rest of the development cohort.

The initial smoke attempt found an MAE field wiring error at evaluation.
The training and cached reconstructions were verified and reused after
correcting the evaluator. The initial failure remains in the experiment
registry. A source-only fit from the earlier candidate configuration is
archived, and the shared source checkpoint was refit with the approved
cohort configuration.

Development mean paired PSNR differences were +0.899 dB for Frozen
versus Sinc, +0.187 dB for Adapted versus Frozen, +0.861 dB for Scratch
versus Sinc and +0.225 dB for Adapted versus Scratch. Development
reference metrics were computed once the fits were complete.

Within-volume validation trajectories were finite throughout. Adapted
selected the 2,000-step checkpoint on all three scans. Scratch selected
steps 2,000, 1,800 and 1,600. Target fits took about 28–30 seconds on an
RTX 2080 Ti. The proposed 2,000-step budget and Adam learning rate of
0.0001 were retained for both Adapted and Scratch. Several checkpoints
were selected at the budget boundary, so the formal comparison addresses
performance at matched compute.

[Development measurements](../results/RQ1_per_subject_development.csv) ·
[Training summary](../results/RQ1_training_summary.csv) ·
[Frozen configuration](../configs/rq1_frozen.json)
