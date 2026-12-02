# EXP-RQ1 · Effectiveness of Subject-Specific Self-Supervised Learning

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
