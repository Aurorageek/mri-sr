# MRI-SR empirical study

## Stage 2

The same IXI-T1 cohort is used for RQ2's r=2/r=4 comparison and RQ3's
Haar and Fourier loss comparison. The Stage 2 commands reuse local RQ1
checkpoints, reconstructions, and prepared inputs by their checksums.

- [Stage 2 protocol](reports/STAGE2_PROTOCOL.md)
- [Stage 2 report](reports/STAGE2_REPORT.md)
- [Scale experiment](reports/RQ2_REPORT.md)
- [Frequency-loss experiment](reports/RQ3_REPORT.md)
- [Frequency-loss implementation audit](reports/RQ3_literature_and_implementation.md)
- [Run registry](results/stage2_experiment_registry.csv)

```powershell
python -m empirical_study.scripts.prepare_stage2
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq2_scale
python -m empirical_study.scripts.run_rq3_loss
python -m empirical_study.scripts.analyze_frequency
python -m empirical_study.scripts.generate_stage2_figures
python -m empirical_study.scripts.report_stage2
```

Rerun the relevant command to resume from the durable validation-step
checkpoint. Figure 5 uses local IXI slices and is generated locally by
the figure command. The quantitative figures and reports are versioned.

## Stage 1

We test the value of learning from a target IXI-T1 MRI at simulated r = 2.
The four methods are Sinc, SMORE-Frozen, SMORE-Adapted and SMORE-Scratch.

- [Experiment protocol](EXPERIMENT_PROTOCOL.md)
- [Current status](CURRENT_STATUS.md)
- [Formal report](reports/RQ1_REPORT.md)
- [Per-subject measurements](results/RQ1_per_subject.csv)
- [Paper figures](figures/)
- [Historical EXP016 baseline](../improvements/experiments/EXP016/analysis.md)

From the repository root, using the existing `mri` Conda environment:

```powershell
python -m empirical_study.scripts.prepare_data
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq1 --split development
python -m empirical_study.scripts.freeze_rq1
python -m empirical_study.scripts.run_rq1 --split test
python -m empirical_study.scripts.make_figures
python -m empirical_study.scripts.make_report
```

The official [IXI dataset](https://brain-development.org/ixi-dataset/) is
distributed under CC BY-SA 3.0. Put the T1 files named in
[subject_split.yaml](configs/subject_split.yaml) in `data/raw/ixi`. The
acquisition manifest identifies each input by SHA-256.

Checkpoints, NIfTI reconstructions, prepared inputs and TensorBoard event
files are local outputs. CSV curves, run metadata and report figures are
versioned. Qualitative figures display derived MRI slices, so retain the IXI
attribution when reusing them.
