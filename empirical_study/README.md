# MRI-SR empirical study

## Stage 4

Twenty-four new IXI-T1 participants independently validate the frozen
Stage 1–3 settings. Compare their paired effects with the eight original
participants and the combined description. A 12-target supplement
changes the single-subject pretraining source and reuses the main
validation controls.

- [Frozen protocol and run commands](reports/STAGE4_PROTOCOL.md)
- [Stage 4 report](reports/STAGE4_REPORT.md)
- [Source sensitivity report](reports/SOURCE_SENSITIVITY_REPORT.md)
- [Final manuscript report](reports/EMPIRICAL_STUDY_FINAL_REPORT.md)
- [Subject manifest](results/stage4_subject_manifest.csv)
- [Run matrix and status](results/stage4_run_matrix.csv)
- [Per-subject metrics](results/stage4_subject_metrics.csv)
- [Paired statistics](results/stage4_paired_statistics.csv)
- [Figure index](reports/STAGE4_FIGURES.md)

Use the `mri` Conda environment with the versions in
[environment.json](results/environment.json). Keep the full IXI-T1
archive and private filename map in `data/stage4/`. For a fresh rerun,
provide both historical source checkpoints, their fit metadata and
the prior acquisition manifests. Extract the 24 historical IXI-T1
files into `data/raw/ixi/` before running cohort selection. Their
numeric IDs are exactly the unique matches of `IXI[0-9]{3}` in the
Markdown, YAML, JSON, CSV and Python patches through commit `484bb72`.
This recreates the archived exclusion set and mirror-overlap check.
Verify the selected hashes against the manifest and retain the private
mapping locally. The supplement trains its additional sources locally.

Reissue the same `run_stage4 --phase validation` or `--phase supplement`
command after a recoverable failure. One process owns the matrix at a
time. The `--subjects` option selects a sequential batch of aliases.
Run `analyze_stage4`, `figures_stage4` and `report_stage4` in that order
after execution. The `--partial` flag writes clearly labeled local
interim results. Only the full report generator updates the manuscript
and archives the Stage 3 version.

## Stage 3

Stage 3 tests acquisition-model matching (RQ4) and a same-grid
WDSR-B-inspired backbone (RQ5) using the same IXI-T1 subjects.

- [Literature audit](reports/STAGE3_LITERATURE.md)
- [Stage 3 protocol](reports/STAGE3_PROTOCOL.md)
- [Stage 3 report](reports/STAGE3_REPORT.md)
- [Archived Stage 1–3 report](reports/EMPIRICAL_STUDY_STAGE3_REPORT.md)
- [Figure index](reports/STAGE3_FIGURES.md)
- [Registry](results/stage3_experiment_registry.csv)

Use the existing Windows `mri` Conda environment from the repo root:

```powershell
python -m empirical_study.scripts.prepare_stage3
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_stage3 --phase all
python -m empirical_study.scripts.analyze_stage3
python -m empirical_study.scripts.figures_stage3
python -m empirical_study.scripts.report_stage3
```

The pipeline runs a development pilot before each question. Use
`--phase rq4` for the acquisition comparison alone and `--phase rq5`
to continue from completed RQ4. Re-running the same phase checks
the frozen input and source digests before reusing a completed fit or
resuming from its last durable validation boundary. Coarse and
reconstructed NIfTI volumes, fit checkpoints and slice-bearing figures
are local outputs.

For a clean rerun on a second machine, start an isolated worktree at
protocol commit `fcb9ae1`. Overlay only the reporting and figure
entry points from the completed branch. This creates fresh observation
and run files alongside the historical RQ1/RQ2/RQ3 tables used by the
final report.

```powershell
git worktree add --detach ../MRI_SR_stage3_rerun fcb9ae1
git -C ../MRI_SR_stage3_rerun restore --source research/empirical-study --worktree -- empirical_study/scripts/analyze_stage3.py empirical_study/scripts/figures_stage3.py empirical_study/scripts/report_stage3.py empirical_study/scripts/generate_stage2_figures.py
Set-Location ../MRI_SR_stage3_rerun
```

Supply the IXI-T1 files listed in `configs/subject_split.yaml` under
`data/raw/ixi/`. To run the full test suite in the fresh worktree,
first build the RQ1 test input with
`python -m empirical_study.scripts.prepare_data`. Then run the Stage 3
commands above. The reporting and figure scripts may also be called
directly in the delivered workspace to rebuild their artifacts.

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
