# Empirical study status

## Stage 3

Stage 3 completed 54 GPU fits (six development, 48 formal) and 64
unique formal reconstructions on the original eight targets.
Matched-minus-Legacy mean paired PSNR was +0.131 dB in No Gap
and +0.397 dB in With Gap. WDSR-minus-matched-EDSR mean paired
PSNR was +0.030 and −0.011 dB, respectively. WDSR used more fit time
and GPU memory in both conditions.

- [Stage 3 report](reports/STAGE3_REPORT.md)
- [Final five-question report](reports/EMPIRICAL_STUDY_FINAL_REPORT.md)
- [Figure index](reports/STAGE3_FIGURES.md)
- [Run registry](results/stage3_experiment_registry.csv)

## Stage 2

Stage 2 extends the original cohort across scales and compares
frequency-domain training objectives under the same r=2 initialization.
See the [Stage 2 protocol](reports/STAGE2_PROTOCOL.md).

RQ2 completed all four methods on the eight targets at r=4. The mean
Adapted-minus-Frozen PSNR gain was +0.117 dB at r=4 and +0.146 dB
at r=2. The within-subject gain fell in six cases and rose in two.
[RQ2 report](reports/RQ2_REPORT.md)

RQ3 completed the matched r=2 loss comparison on the eight targets.
The frozen auxiliary weights were 0.05 for Haar and 2.0 for Fourier.
Relative to spatial L1, mean PSNR changed by −0.003 and −0.015 dB,
respectively. Stage 2 completed 33 formal and 10 development fits.

- [Stage 2 report](reports/STAGE2_REPORT.md)
- [RQ3 report](reports/RQ3_REPORT.md)
- [Figure index](reports/STAGE2_FIGURES.md)
- [Run registry](results/stage2_experiment_registry.csv)

## Stage 1

The pre-study code and experiment history are recorded at `5e3f51f`
on the backup branch. The EXP016 baseline and data acquisition path have
been audited.

The four-method development workflow completed on three subjects,
including a one-subject smoke test. The study is frozen as
`rq1_6c0e71d80105`. The formal cohort contains eight newly downloaded
IXI-T1 subjects identified before target fitting.

Formal evaluation completed for all 8 subjects and all 32
method–subject pairs. The 17 formal fits include the shared source fit.
Adapted improved PSNR by 0.146 dB over Frozen on average and by 0.104 to
0.187 dB across subjects. HFEN improved in five subjects and rose in three.

- [Development pilot](reports/DEV_PILOT.md)
- [Frozen protocol](configs/rq1_frozen.json)
- [Subject split](configs/subject_split.yaml)
- [Formal report](reports/RQ1_REPORT.md)
- [Per-subject results](results/RQ1_per_subject.csv)
- [Run registry](results/RQ1_experiment_registry.csv)
- [Paper figures](figures/)
