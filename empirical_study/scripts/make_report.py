"""Write the RQ1 report from the formal tables and training logs."""

from collections import Counter
from statistics import mean, median

from empirical_study.scripts.eval_rq1 import LABELS, METHODS, table_path
from empirical_study.scripts.make_figures import axial_case, read_csv, read_curves, short_id
from empirical_study.scripts.rq1_common import STUDY_ROOT, load_config, read_json, split_lists

REPORTS = STUDY_ROOT / "reports"


def metric_table(summary):
    fields = ("psnr", "ssim", "mae", "gradient_mae", "hfen")
    lines = [
        "| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | R-gradient MAE ↓ | HFEN ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = []
        for metric in fields:
            row = summary[method, metric]
            digits = 4 if metric in ("ssim", "hfen") else 3
            values.append(f"{float(row['mean']):.{digits}f} ± {float(row['std']):.{digits}f}")
        lines.append(f"| {LABELS[method]} | {' | '.join(values)} |")
    return "\n".join(lines)


def contrast_table(contrasts):
    lines = [
        "| Paired comparison | Mean ΔPSNR (dB) | Median ΔPSNR (dB) | Mean ΔSSIM |",
        "PSNR wins | SSIM wins | PSNR dz | PSNR Wilcoxon p |",
    ]
    lines = [" ".join(lines), "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, values in contrasts.items():
        psnr = values["psnr"]
        ssim = values["ssim"]
        lines.append(f"| {name} | {float(psnr['mean_diff']):+.3f} | "
                     f"{float(psnr['median_diff']):+.3f} | {float(ssim['mean_diff']):+.5f} | "
                     f"{psnr['wins']}/{psnr['n']} | {ssim['wins']}/{ssim['n']} | "
                     f"{float(psnr['cohen_dz']):+.2f} | {float(psnr['wilcoxon_p']):.4f} |")
    return "\n".join(lines)


def convergence_text(by_subject):
    logs = [{
        method: read_curves(values[method])[1] for method in ("adapted", "scratch")
    } for values in by_subject.values()]
    labels = {"adapted": "Adapted", "scratch": "Scratch"}
    lines = [
        "| Method | Median step-zero L1 | Median final-step L1 | Median best L1 | Selected steps |",
        "|---|---:|---:|---:|---|",
    ]
    for method, name in labels.items():
        val_logs = [log[method] for log in logs]
        initial = median(float(log[0]["val_l1"]) for log in val_logs)
        final = median(float(log[-1]["val_l1"]) for log in val_logs)
        best = median(float(log[-1]["best_val_l1"]) for log in val_logs)
        steps = Counter(int(log[-1]["best_step"]) for log in val_logs)
        selected = ", ".join(f"{step} ({count})" for step, count in sorted(steps.items()))
        lines.append(f"| {name} | {initial:.6f} | {final:.6f} | {best:.6f} | {selected} |")

    earliest = sum(float(log["adapted"][0]["val_l1"]) < float(log["scratch"][0]["val_l1"])
                   for log in logs)
    best = sum(float(log["adapted"][-1]["best_val_l1"]) < float(log["scratch"][-1]["best_val_l1"])
               for log in logs)
    n = len(logs)
    return "\n".join(lines) + (
        f"\n\nAdapted started with lower internal L1 on {earliest}/{n} targets and reached lower "
        f"best internal L1 on {best}/{n}. The starting difference measures the advantage of "
        "an already trained initialization. The wall-clock curves start at the target fit and "
        "exclude the separately measured shared source fit. Selected checkpoints can occur near "
        "the budget boundary, so these curves support matched-budget conclusions only."
    )


def cost_table(by_subject):
    lines = [
        "| Method | Shared source fit (s) | Target fit (s) | Inference incl. Sinc (s) | "
        "Amortized total (s) | Peak target GPU (MiB) | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        rows = [values[method] for values in by_subject.values()]

        def avg(key):
            return mean(float(row[key]) for row in rows)

        source, target, inference = (avg(key) for key in (
            "source_training_time", "target_training_time", "inference_time",
        ))
        total = source / len(rows) + target + inference
        peak = max(float(row["peak_gpu_memory"]) for row in rows)
        lines.append(f"| {LABELS[method]} | {source:.2f} | {target:.2f} | {inference:.3f} | "
                     f"{total:.2f} | {peak:.1f} | {int(rows[0]['parameter_count']):,} |")
    return "\n".join(lines)


def describe(values):
    psnr = values["psnr"]
    gain = float(psnr["mean_diff"])
    verb = "increased" if gain >= 0 else "decreased"
    return f"{verb} mean PSNR by {abs(gain):.3f} dB and improved {psnr['wins']}/{psnr['n']} targets"


def roi_errors(subject, records):
    _, errors, crop, _ = axial_case(subject, records)
    return {method: float(error[crop].mean()) for method, error in zip(METHODS, errors)}


def main():
    cfg = load_config()
    lists = split_lists(cfg)
    lock = read_json(STUDY_ROOT / "configs/rq1_frozen.json")
    rows = read_csv(table_path("per_subject", "test"))
    by_subject = {}
    for row in rows:
        by_subject.setdefault(row["subject_id"], {})[row["method"]] = row
    if (list(by_subject) != lists["test"] or len(rows) != len(lists["test"]) * len(METHODS)
            or any(set(row) != set(METHODS) for row in by_subject.values())
            or {row["config_id"] for row in rows} != {lock["config_id"]}):
        raise ValueError("The report requires all four methods on the frozen test cohort.")

    summary = {(row["method"], row["metric"]): row for row in read_csv(table_path("summary", "test"))}
    contrasts = {}
    for row in read_csv(table_path("paired_comparison", "test")):
        contrasts.setdefault(row["comparison"], {})[row["metric"]] = row
    gains = {subject: float(values["adapted"]["psnr"]) - float(values["frozen"]["psnr"])
             for subject, values in by_subject.items()}
    gain = contrasts["Adapted - Frozen"]["psnr"]
    typical = min(gains, key=lambda s: abs(gains[s] - median(gains.values())))
    worst = min(gains, key=gains.get)
    best = max(gains, key=gains.get)
    mean_gain = float(gain["mean_diff"])
    gain_ssim = float(contrasts["Adapted - Frozen"]["ssim"]["mean_diff"])
    gain_hfen = contrasts["Adapted - Frozen"]["hfen"]
    fit_mean = float(summary["adapted", "target_training_time"]["mean"])
    frozen_share = (float(contrasts["Frozen - Sinc"]["psnr"]["mean_diff"])
                    / float(contrasts["Adapted - Sinc"]["psnr"]["mean_diff"]))
    weak = sum(g <= 0 for g in gains.values())
    top_method = max(METHODS, key=lambda m: float(summary[m, "psnr"]["mean"]))
    contrast_sentence = (
        f"Adapted {describe(contrasts['Adapted - Scratch'])} relative to Scratch "
        "at equal target training steps."
    )
    failure_values = by_subject[worst]
    failure_hfen = float(failure_values["adapted"]["hfen"]) - float(failure_values["frozen"]["hfen"])
    failure_ssim = float(failure_values["adapted"]["ssim"]) - float(failure_values["frozen"]["ssim"])
    peak_source = next(float(row["source_peak_gpu_memory"]) for row in rows if row["method"] == "frozen")
    typical_roi = roi_errors(typical, by_subject[typical])
    failure_roi = roi_errors(worst, failure_values)

    report = f"""# EXP-RQ1 · Effectiveness of Subject-Specific Self-Supervised Learning

## 1. Research question

How much does learning from the target MRI itself improve r = 2
through-plane super-resolution on IXI-T1?

## 2. Motivation

Subject-specific training can exploit within-scan structure. A source-trained
model may already learn much of the same restoration, so Sinc alone cannot
isolate the benefit of target adaptation. We compare Adapted directly with
Frozen starting from the exact same source checkpoint.

## 3. Experimental design

The frozen run used one source fit of {lock['source_steps']} steps and
{lock['target_steps']} target steps each for Adapted and Scratch. There were
8 targets, 17 formal fits including the shared source fit, and 32
reconstructions. The configuration fingerprint is `{lock['config_id']}`.
Development subjects were run first, and the protocol was frozen before
any test training. See the [freeze record](../configs/rq1_frozen.json)
and the [development results](../results/RQ1_per_subject_development.csv).

## 4. Four learning strategies

- **Sinc** interpolates the simulated target LR on the reference grid.
- **Frozen** applies the source EDSR in evaluation mode with gradients
  disabled. Weight hashes before and after inference match for all targets.
- **Adapted** starts from the same source checkpoint and adapts independently
  to each target. The initial state hashes match the corresponding Frozen models.
- **Scratch** starts from independent, seeded random weights and trains on
  the same samples as Adapted with the same target budget.

[Figure 1 · Four learning strategies](../figures/fig01_four_learning_strategies.pdf)

## 5. Dataset and subject split

- Source · {lists['source'][0]}
- Development · {', '.join(lists['development'])}
- Test · {', '.join(lists['test'])}

The test IDs were newly downloaded and absent from the locally available
historical code and outputs. Subject selection used ascending ID and
geometry eligibility. The source is from Guy's Hospital and the test set
covers Guy's and Hammersmith. The [IXI dataset](https://brain-development.org/ixi-dataset/)
is distributed under CC BY-SA 3.0. See the [split](../configs/subject_split.yaml)
and [acquisition manifest](../results/lr_manifest.json) for source and geometry.

## 6. Implementation details

We reused the EXP016 Paper-Aligned SMORE baseline. In canonical RAS+,
acquisition simulation applies Rect × Fermi to R, decimates by two, and
returns to the original sampling grid with Fourier Sinc. The self-supervised
pseudo-targets are A–S planes from the Sinc-interpolated LR alone. Single-direction
inference uses R–A planes. Validation uses a fixed patch bank from held-out
R slices and picks the lowest internal L1 at a positive step. The EDSR has
592,065 parameters. The normalized 3D LoG error and R-gradient MAE serve as
structural proxies. Details are in the [protocol](../EXPERIMENT_PROTOCOL.md).

## 7. Quantitative results

Mean ± sample SD across 8 subjects. PSNR uses a subject-specific intensity
range, and raw MAE and gradient MAE reflect the original intensity scales.

{metric_table(summary)}

{contrast_table(contrasts)}

The primary contrast, Adapted minus Frozen, had a mean PSNR difference of
**{mean_gain:+.3f} dB** and mean SSIM difference of **{gain_ssim:+.5f}**.
The PSNR differences spanned **{min(gains.values()):+.3f} to {max(gains.values()):+.3f} dB**.
HFEN changed by **{float(gain_hfen['mean_diff']):+.5f}** on average.
It improved in {gain_hfen['wins']}/8 subjects and worsened in {gain_hfen['losses']}/8.
Wilcoxon p-values are descriptive and unadjusted.

[Figure 2 · Quantitative comparison](../figures/fig02_quantitative_comparison.pdf) ·
[Figure 3 · Subject-specific adaptation](../figures/fig03_subject_specific_adaptation.pdf) ·
[Subject metrics](../results/RQ1_per_subject.csv) · [Full summary](../results/RQ1_summary.csv) ·
[Paired statistics](../results/RQ1_paired_comparison.csv) ·
[Paired subject differences](../results/RQ1_paired_differences.csv)

## 8. Qualitative results

Figure 5 shows {typical}, the case nearest the median adaptation gain. Each
column uses the same physical axial location, displayed voxel proportions,
grayscale window and ROI. Error maps use one shared scale within the case.
In this crop, MAE was {typical_roi['sinc']:.2f} for Sinc,
{typical_roi['frozen']:.2f} for Frozen, {typical_roi['adapted']:.2f} for Adapted,
and {typical_roi['scratch']:.2f} for Scratch, in original intensity units.

[Figure 5 · Qualitative MRI reconstruction](../figures/fig05_qualitative_reconstruction.pdf)

## 9. Convergence analysis

{convergence_text(by_subject)}

[Figure 4 · Convergence for {short_id(next(iter(by_subject)))}](../figures/fig04_convergence.pdf) ·
[All target convergence panels](../figures/convergence/) ·
[Training summary](../results/RQ1_training_summary.csv)

## 10. Computational cost

{cost_table(by_subject)}

Inference includes Sinc and, for learned models, GPU reconstruction.
Target fit time includes internal validation. The source fit is shared
and reached {peak_source:.1f} MiB peak allocated GPU memory. The table
amortizes it over eight targets. The per-subject CSV also includes a total
that charges the full source fit to one target and the two GPU memory peaks
for fitting and inference.
Times exclude input loading, patch-bank construction, reconstruction-file
writes, and artificial degradation. Fit timing includes in-loop logging
and writes of improved validation checkpoints.

[Figure 6 · Accuracy and efficiency](../figures/fig06_accuracy_efficiency.pdf)

## 11. Failure cases

The minimum incremental benefit occurred on **{worst}**.
Relative to Frozen, Adapted changed PSNR by **{gains[worst]:+.3f} dB**,
SSIM by **{failure_ssim:+.5f}**, and HFEN by **{failure_hfen:+.5f}**.
Figure 7 shows the axial crop and aligned error maps. Residuals in
both Frozen and Adapted are concentrated near high-contrast boundaries.
The whole-crop MAE was {failure_roi['frozen']:.2f} for Frozen and
{failure_roi['adapted']:.2f} for Adapted in original intensity units.
The largest incremental PSNR gain was on **{best}**, at **{gains[best]:+.3f} dB**.
Adapted had nonpositive PSNR gain on {weak}/8 subjects.

[Figure 7 · Lowest adaptation benefit](../figures/fig07_failure_case.pdf)

## 12. Discussion

1. Scratch {describe(contrasts['Scratch - Sinc'])} relative to Sinc,
   showing how the target-only fit performed.
2. Frozen {describe(contrasts['Frozen - Sinc'])} relative to Sinc.
   The shared model transfers at the measured cost of inference.
3. Adapted {describe(contrasts['Adapted - Frozen'])} relative to Frozen.
   The spread and win count characterize how consistent the added target
   fit was across subjects.
4. {contrast_sentence} The internal curves characterize its early
   advantage. The matched-budget experiment measures gains from source
   initialization without establishing an eventual convergence advantage.

Frozen captured {frozen_share:.0%} of the measured mean Adapted-versus-Sinc
PSNR gain. Adaptation added {fit_mean:.1f} seconds of target training on
average. This is the measured trade-off for recovering the remaining
{mean_gain:.3f} dB, with weaker agreement on HFEN. The study uses no
prespecified practical threshold for that marginal gain.

## 13. Limitations

The eight tests are from the same IXI dataset and use a simulated
degradation at one scale and one direction. One source scan limits what
can be inferred about source choice. The reference is anisotropic, there
is no clinical reader study, and the Fermi transition width varies with axis
length between training and acquisition. Training data and internal
validation come from nearby slices in the same derived volume. Outcomes are
conditional on the frozen optimizer, single target seed and budget.
Paired estimates do not establish effects for other scanners or clinical
acquisitions. Final convergence and clinical structure preservation
cannot be established from these data.

## 14. Conclusion

**{LABELS[top_method]}** had the highest mean PSNR on this cohort.
Subject-specific adaptation shifted mean PSNR by **{mean_gain:+.3f} dB**
and mean SSIM by **{gain_ssim:+.5f}** relative to a shared frozen model.
The additional target fit time and the per-subject distribution are the
basis for judging whether the measured gain justifies adaptation.

## 15. Reproduction

Run from the repository root in the existing Python 3.11 `mri` environment.
See the [README](../README.md) and [registry](../results/RQ1_experiment_registry.csv).

```powershell
python -m empirical_study.scripts.prepare_data
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq1 --split development
python -m empirical_study.scripts.freeze_rq1
python -m empirical_study.scripts.run_rq1 --split test
python -m empirical_study.scripts.make_figures
python -m empirical_study.scripts.make_report
```
"""
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "RQ1_REPORT.md").write_text(report, encoding="utf-8")
    print("Wrote reports/RQ1_REPORT.md")


if __name__ == "__main__":
    main()
