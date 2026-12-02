"""Write the Stage 2 registry and results-based research reports."""

import argparse
from collections import defaultdict
from statistics import mean, median, stdev

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import write_csv
from empirical_study.scripts.make_figures import axial_case
from empirical_study.scripts.stage2_common import LABELS, LOGS, RESULTS, read_csv

REPORTS = rq.STUDY_ROOT / "reports"
STRATEGIES = ("sinc", "frozen", "adapted", "scratch")
VARIANTS = ("adapted", "wavelet", "fourier")


def result_registry():
    fits = {}
    failures = []
    for path in sorted(LOGS.glob("rq*")):
        origin_path, fit_path = path / "stage2_origin.json", path / "meta.json"
        if origin_path.exists():
            origin = rq.read_json(origin_path)
            fit = rq.read_json(fit_path) if fit_path.exists() else {}
            status = fit.get("status", "failed" if any(path.glob("failure_*.json")) else "incomplete")
            fits[path.name] = {
                "run_id": path.name, "record": "fit", "method": origin["role"],
                "scale": origin["scale"], "subject_id": origin["subject"],
                "config_id": origin["config_id"], "code_commit": origin["code_commit"],
                "seed": origin["seed"], "target_training_steps": origin["max_steps"] if origin["role"] != "source" else 0,
                "source_training_steps": origin["max_steps"] if origin["role"] == "source" else "",
                "auxiliary_weight": origin["auxiliary_weight"] if origin["auxiliary_weight"] is not None else "",
                "source_checkpoint_sha256": fit.get("init_checkpoint_sha256", ""),
                "checkpoint_sha256": fit.get("checkpoint_best_sha256", ""),
                "checkpoint_path": fit.get("checkpoint_best", ""),
                "input_sha256": origin["g_sha256"], "target_training_time": fit.get("train_seconds", 0)
                if origin["role"] != "source" else 0,
                "source_training_time": fit.get("train_seconds", 0) if origin["role"] == "source" else 0,
                "peak_gpu_memory": fit.get("peak_gpu_mb", ""),
                "initial_weights_sha256": fit.get("init_weights_sha256", ""),
                "status": status, "log_path": (fit_path if fit else origin_path).relative_to(rq.PROJECT_ROOT).as_posix(),
            }
        for failure_path in sorted(path.glob("failure_*.json")):
            event = rq.read_json(failure_path)
            failures.append({
                "run_id": event["attempt_id"], "parent_run_id": event["run_id"],
                "record": "failure", "method": event["role"], "subject_id": event["subject"],
                "status": "failed", "failure_reason": event["error"],
                "log_path": failure_path.relative_to(rq.PROJECT_ROOT).as_posix(),
            })
    measurements = {}
    for filename in ("RQ2_development_smoke.csv", "RQ2_per_subject.csv", "RQ3_per_subject.csv"):
        path = RESULTS / filename
        if path.exists():
            for row in read_csv(path):
                run = row["run_id"]
                measurements[run] = {
                    **row, "record": "evaluation",
                    "auxiliary_weight": fits.get(run, {}).get("auxiliary_weight", ""),
                    "log_path": path.relative_to(rq.PROJECT_ROOT).as_posix(),
                }
    registry = dict(fits)
    for run, measurement in measurements.items():
        registry[run] = {**fits.get(run, {}), **measurement,
                         "record": "fit + evaluation" if run in fits else "evaluation"}
    rows = [*registry.values(), *failures]
    fields = dict.fromkeys(key for row in rows for key in row)
    write_csv(RESULTS / "stage2_experiment_registry.csv",
              [{key: row.get(key, "") for key in fields} for row in rows])
    return list(fits.values()), failures


def metric_table(rows, keys, methods, scale):
    groups = {method: [row for row in rows if row["method"] == method and int(row["scale"]) == scale]
              for method in methods}
    labels = {"psnr": "PSNR (dB)", "ssim": "SSIM", "mae": "MAE (a.u.)",
              "gradient_mae": "R-gradient MAE", "hfen": "HFEN", "target_training_time": "Target fit (s)",
              "source_training_time": "Shared source fit (s)", "inference_time": "Inference incl. Sinc (s)",
              "hf_complex_error": "HF complex error", "hf_energy_ratio": "HF energy ratio"}
    lines = ["| Method | " + " | ".join(labels[key] for key in keys) + " |",
             "|---|" + "---:|" * len(keys)]
    for method in methods:
        cells = []
        for key in keys:
            values = [float(row[key]) for row in groups[method]]
            digits = 4 if key in ("ssim", "hfen", "hf_complex_error", "hf_energy_ratio") else 3
            cells.append(f"{mean(values):.{digits}f} ± {stdev(values):.{digits}f}")
        name = "Spatial L1" if method == "adapted" and methods == VARIANTS else LABELS[method]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def qualitative_roi_error(subject, scale, rows, methods):
    records = {row["method"]: row for row in rows
               if row["subject_id"] == subject and int(row["scale"]) == scale}
    _, errors, crop, _ = axial_case(subject, records, methods)
    return {method: float(error[crop].mean()) for method, error in zip(methods, errors)}


def rq2_report():
    rows = read_csv(RESULTS / "RQ2_per_subject.csv")
    paired = read_csv(RESULTS / "RQ2_paired_comparison.csv")
    individual = read_csv(RESULTS / "RQ2_paired_differences.csv")
    psnr = {(row["scale"], row["contrast"]): row for row in paired if row["metric"] == "psnr"}
    ssim = {(row["scale"], row["contrast"]): row for row in paired if row["metric"] == "ssim"}
    hfen = {(row["scale"], row["contrast"]): row for row in paired if row["metric"] == "hfen"}
    key = "adapted - frozen"
    changes = [row for row in individual if row["scale"] == "4-2" and row["contrast"] == key
               and row["metric"] == "psnr"]
    adapt_r4 = [row for row in individual if row["scale"] == "4" and row["contrast"] == key
                and row["metric"] == "psnr"]
    extreme = min(adapt_r4, key=lambda row: float(row["improvement"]))
    middle = median(float(row["improvement"]) for row in adapt_r4)
    typical = min(adapt_r4, key=lambda row: abs(float(row["improvement"]) - middle))
    local = qualitative_roi_error(extreme["subject_id"], 4, rows, STRATEGIES)
    increase = [row["subject_id"].split("-")[0] for row in changes if float(row["improvement"]) > 0]
    decrease = [row["subject_id"].split("-")[0] for row in changes if float(row["improvement"]) < 0]
    table = ["| Paired PSNR gain (dB) | r=2 | r=4 | r=4 minus r=2 |",
             "|---|---:|---:|---:|"]
    for contrast in ("scratch - sinc", "frozen - sinc", key, "adapted - scratch"):
        cells = [f"{float(psnr[scale, contrast]['mean_improvement']):+.3f} "
                 f"({psnr[scale, contrast]['wins']}/8 positive)" for scale in ("2", "4", "4-2")]
        name = " − ".join(LABELS[m] for m in contrast.split(" - "))
        table.append(f"| {name} | {' | '.join(cells)} |")
    selected = "\n".join(table)
    metrics = metric_table(rows, ("psnr", "ssim", "mae", "gradient_mae", "hfen", "target_training_time"),
                           STRATEGIES, 4)
    r2_metrics = metric_table(rows, ("psnr", "ssim", "mae", "gradient_mae", "hfen", "target_training_time"),
                              STRATEGIES, 2)
    cost_keys = ("source_training_time", "target_training_time", "inference_time")
    cost_r2 = metric_table(rows, cost_keys, STRATEGIES, 2)
    cost_r4 = metric_table(rows, cost_keys, STRATEGIES, 4)
    worst_gain = float(extreme["improvement"])
    delta = float(psnr["4-2", key]["mean_improvement"])
    scale_conclusion = ("The marginal adaptation gain increased on average in this experiment."
                        if delta > 0 else "The marginal adaptation gain fell on average in this experiment."
                        if delta < 0 else "Mean marginal adaptation gain was unchanged across these scales.")
    report = f"""# RQ2 · Learning strategies across simulated scales

RQ2 extends the frozen RQ1 cohort from r=2 to r=4. The same source,
development and eight test subjects were used. RQ1 r=2 metrics and
reconstruction hashes were reused. The r=4 run trained a new source for
3,000 updates and adapted or trained from scratch for 2,000 updates per
target. A four-method run on IXI012 preceded the configuration lock.

## Geometry and controls

IXI reference spacing is about 1.2 mm along R and 0.9375 mm along A/S.
At r=4, coarse R sampling is about 4.8 mm. Working volumes of 132 or 152
voxels along R gave 33 or 38 coarse samples. The reflected margins were
cropped after Sinc and the original reference affine was restored. The
r=2 and r=4 comparison includes this documented boundary difference.
The optimizer, network, regularization, slice validation and evaluation
region were inherited from RQ1. No target reference guided selection.
The same eight targets previously participated in RQ1, so the comparison
is a within-cohort extension.

## r=4 results

Mean ± sample SD across eight subjects.

{metrics}

## r=2 reference comparison

{r2_metrics}

## Wall-clock cost

The shared L1 source is fitted once per scale. The mean ± SD table repeats
the applicable source cost for Frozen and Adapted. Inference includes Sinc.

**r=2**

{cost_r2}

**r=4**

{cost_r4}

## Paired comparison

{selected}

Primary contrast mean change in PSNR gain is **{delta:+.3f} dB**.
{scale_conclusion} A larger simulated scale also changes passive
interpolation quality and the learned degradation. This is a paired
within-cohort result at two scales. It cannot establish a general monotonic
relationship between missing bandwidth and the value of internal learning.
Individual gain increased for {', '.join(increase) or 'no subjects'} and
decreased for {', '.join(decrease) or 'no subjects'}.
SSIM gives a different picture. Mean incremental SSIM changed from
{float(ssim['2', key]['mean_improvement']):+.5f} to {float(ssim['4', key]['mean_improvement']):+.5f},
with a larger SSIM gain in {ssim['4-2', key]['wins']}/8 subjects.
Mean added HFEN reduction rose from {float(hfen['2', key]['mean_improvement']):+.5f}
to {float(hfen['4', key]['mean_improvement']):+.5f}, with a larger
reduction in {hfen['4-2', key]['wins']}/8 subjects. HFEN is a LoG-based
spatial error. The complex-band analysis separately checks coefficient alignment.

The r=4 case closest to median adaptation benefit is {typical['subject_id']}.
The lowest-gain case is {extreme['subject_id']} at {worst_gain:+.3f} dB.
Their axial figures show matched physical coordinates, crops and error
scales. In the minimum-gain crop, MAE was {local['frozen']:.2f} for Frozen
and {local['adapted']:.2f} for Adapted in original intensity units.
Band-like errors along high-contrast boundaries remain visible.
Use the complex spectral comparison to judge whether added
energy in this cohort approaches the reference in phase and magnitude.

Positive paired values denote improvement for all metrics. The CSVs
include medians, SDs, extrema, wins and standardized paired effects.
Wilcoxon results are unadjusted and exploratory across multiple metrics.

[Scale plot](../figures/stage2/fig01_scale_dependent_performance.pdf) ·
[Paired adaptation plot](../figures/stage2/fig02_adaptation_across_scales.pdf) ·
[Measurements](../results/RQ2_per_subject.csv) ·
[Paired results](../results/RQ2_paired_comparison.csv) ·
[Individual gains](../results/RQ2_paired_differences.csv) ·
[Acquisition geometry](../results/rq2_r4_acquisition.json) ·
[Configuration lock](../configs/rq2_frozen.json)
"""
    (REPORTS / "RQ2_REPORT.md").write_text(report, encoding="utf-8")
    return delta, adapt_r4


def rq3_report():
    rows = read_csv(RESULTS / "RQ3_per_subject.csv")
    freq = read_csv(RESULTS / "frequency_metrics.csv")
    metrics = {(row["subject_id"], row["method"]): row for row in freq if row["scale"] == "2"}
    all_rows = [{**row, **{k: metrics[row["subject_id"], row["method"]][k]
                            for k in ("hf_complex_error", "hf_energy_ratio")}}
                for row in rows]
    table = metric_table(all_rows, ("psnr", "ssim", "hfen", "hf_complex_error",
                                   "hf_energy_ratio", "target_training_time"), VARIANTS, 2)
    ids = sorted({row["subject_id"] for row in rows})
    row_lookup = {(row["subject_id"], row["method"]): row for row in all_rows}
    contrast_table = ["| Added term | ΔPSNR ↑ | ΔSSIM ↑ | HFEN reduction ↑ | HF complex error reduction ↑ | ΔHF energy ratio |",
                      "|---|---:|---:|---:|---:|---:|"]
    contrast_rows, results = [], {}
    for method in ("wavelet", "fourier"):
        changes = {}
        fields = ("psnr", "ssim", "hfen", "hf_complex_error", "hf_energy_ratio")
        for key in fields:
            sign = -1 if key in ("hfen", "hf_complex_error") else 1
            changes[key] = [sign * (float(row_lookup[s, method][key]) - float(row_lookup[s, "adapted"][key]))
                            for s in ids]
            contrast_rows.extend({"subject_id": s, "method": method, "metric": key,
                                  "change": gain, "positive_means_improvement": key != "hf_energy_ratio"}
                                 for s, gain in zip(ids, changes[key]))
        cells = [f"{mean(changes[key]):+.5f} ({sum(d > 0 for d in changes[key])}/8 positive)"
                 for key in fields]
        contrast_table.append(f"| {LABELS[method]} | {' | '.join(cells)} |")
        results[method] = changes
    write_csv(RESULTS / "RQ3_paired_spectral_and_spatial.csv", contrast_rows)
    combined = "\n".join(contrast_table)
    mismatch_sentences = []
    for method, changes in results.items():
        count = sum(energy > 0 and error <= 0 for energy, error in
                    zip(changes["hf_energy_ratio"], changes["hf_complex_error"]))
        mismatch_sentences.append(
            f"{LABELS[method]} produced more missing-band energy without reducing complex error on {count}/8 subjects.")
    mismatch = " ".join(mismatch_sentences)
    worst_value, worst_method, worst_subject = min(
        (gain, m, s) for m in results for s, gain in zip(ids, results[m]["hf_complex_error"]))
    local = qualitative_roi_error(worst_subject, 2, rows, VARIANTS)
    lock = rq.read_json(rq.STUDY_ROOT / "configs" / "rq3_frozen.json")
    pilot = read_csv(RESULTS / "RQ3_development_loss_scale.csv")
    ratios = defaultdict(list)
    for row in pilot:
        ratios[row["method"], float(row["weight"])].append(float(row["weighted_to_spatial_grad"]))
    weights = ", ".join(f"{LABELS[m]} {w:g} (median output-gradient ratio {median(ratios[m, w]):.3f})"
                        for m, w in lock["weights"].items())
    curves = {
        method: [read_csv(LOGS / row_lookup[s, method]["run_id"] / "val.csv") for s in ids]
        for method in VARIANTS
    }
    best_validation = {
        method: median(float(log[-1]["best_val_l1"]) for log in logs)
        for method, logs in curves.items()
    }

    report = f"""# RQ3 · Frequency-loss components under a common SMORE baseline

All three methods used the RQ1 r=2 spatial-L1 source checkpoint and
2,000 target updates with the same seed and patch stream per subject.
Haar and Fourier changed only the training objective. All checkpoints
were selected by spatial self-supervised validation L1.

Two development subjects, two coefficients per auxiliary term and eight
GPU fits preceded the target run. Selected weights were **{weights}**.
The original 2024 paper did not give verified matching weights. This is
a component comparison under the current 3D acquisition model.

## Quantitative results

Mean ± sample SD across eight subjects.

{table}

Means of paired changes and positive subject counts. For the energy
ratio, a positive change means greater energy and has no quality direction.

{combined}

The least favorable missing-band change was {worst_subject} with
{LABELS[worst_method]}. Its complex error difference (added loss minus L1)
was **{-worst_value:+.5f}**. The associated local
axial figure shows the same input region and error scale for all methods.
Its crop MAE was {local['adapted']:.2f} under L1 and {local[worst_method]:.2f}
under the selected auxiliary loss, in original intensity units.
Spatial and spectral data characterize the simulated reconstruction, and
cannot establish fidelity of any clinically relevant lesion.

Complex missing-band error uses the signed complex coefficients before
reduction. The high-frequency energy ratio can move toward one without
matching spatial phase. {mismatch}
Observed-band error, relative energy error and the
masked residual-energy/alignment decomposition are also recorded.
The cost figure compares target-fit durations on the same RTX 2080 Ti
in separate runs. Stage 2 fit time includes periodic resume snapshots.
Median best spatial validation L1 was {best_validation['adapted']:.6f} for L1,
{best_validation['wavelet']:.6f} for Haar and {best_validation['fourier']:.6f}
for Fourier. These are within-volume validation losses at a common
training budget.

[Literature and implementation](RQ3_literature_and_implementation.md) ·
[Weight freeze](../configs/rq3_frozen.json) ·
[Pilot weights](../results/RQ3_development_weights.csv) ·
[Measured loss and gradient scales](../results/RQ3_development_loss_scale.csv) ·
[Spatial measurements](../results/RQ3_per_subject.csv) ·
[Paired spectral and spatial measurements](../results/RQ3_paired_spectral_and_spatial.csv) ·
[Loss comparison](../figures/stage2/fig03_frequency_loss_comparison.pdf) ·
[Convergence and compute](../figures/stage2/fig06_convergence_and_cost.pdf)
"""
    (REPORTS / "RQ3_REPORT.md").write_text(report, encoding="utf-8")
    return results


def stage_report(delta, adapt_r4, rq3, fits, failures):
    wins = sum(float(row["improvement"]) > 0 for row in adapt_r4)
    paired_r4 = mean(float(row["improvement"]) for row in adapt_r4)
    fit_seconds = sum(float(row["target_training_time"]) + float(row["source_training_time"])
                      for row in fits if row["status"] == "completed")
    completed = len([row for row in fits if row["status"] == "completed"])
    case_delta = float(min(adapt_r4, key=lambda row: float(row["improvement"]))["improvement"])
    ssim_gain = {row["scale"]: row for row in read_csv(RESULTS / "RQ2_paired_comparison.csv")
                 if row["metric"] == "ssim" and row["contrast"] == "adapted - frozen"}
    loss_lines = []
    for name, changes in rq3.items():
        loss_lines.append(f"- **{LABELS[name]}** changed PSNR by {mean(changes['psnr']):+.3f} dB "
                          f"and SSIM by {mean(changes['ssim']):+.5f}. Its mean HFEN reduction was "
                          f"{mean(changes['hfen']):+.5f} and mean complex error reduction was "
                          f"{mean(changes['hf_complex_error']):+.5f}.")
    loss_conclusions = "\n".join(loss_lines)
    spectra = read_csv(RESULTS / "frequency_metrics.csv")
    spectral_table = ["| Scale | Method | HF complex error | HF energy ratio | Residual cosine to HR−Sinc |",
                      "|---:|---|---:|---:|---:|"]
    for scale in (2, 4):
        for method in STRATEGIES:
            selected = [r for r in spectra if r["scale"] == str(scale) and r["method"] == method]
            avg = [mean(float(r[key]) for r in selected)
                   for key in ("hf_complex_error", "hf_energy_ratio", "residual_cosine")]
            cosine = f"{avg[2]:.4f}" if method != "sinc" else "—"
            spectral_table.append(f"| {scale} | {LABELS[method]} | {avg[0]:.4f} | {avg[1]:.4f} | {cosine} |")
    spectral_summary = "\n".join(spectral_table)
    format_direction = "increased" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
    failure_text = (f"{len(failures)} unsuccessful attempts are recorded in the registry."
                    if failures else "The registry contains no failed formal runs.")
    report = f"""# Stage 2 · Scale-dependent internal learning and frequency supervision

Stage 2 completes the prespecified r=4 four-strategy matrix and r=2
frequency-loss matrix on the existing eight-subject IXI-T1 research cohort.
The core architecture remains Paper-Aligned SMORE(3D).

## RQ2 · Adaptation with less observed spatial bandwidth

At r=4 Adapted minus Frozen averaged **{paired_r4:+.3f} dB**, positive in
**{wins}/8**. The change in that paired gain from r=2 was **{delta:+.3f} dB**.
The least favorable r=4 gain was **{case_delta:+.3f} dB**. The four matched
contrasts in the RQ2 report quantify the contributions of target-only
learning, cross-subject transfer, adaptation and pretraining initialization.
The mean PSNR gain {format_direction} with this scale change.
Mean SSIM gain was {float(ssim_gain['2']['mean_improvement']):+.5f} at r=2
and {float(ssim_gain['4']['mean_improvement']):+.5f} at r=4, increasing
in {ssim_gain['4-2']['wins']}/8 scans. Metric choice affects the conclusion.
The design tests one increment in information loss under the current
simulator and the same studied cohort.

[RQ2 report](RQ2_REPORT.md) · [Scale figure](../figures/stage2/fig01_scale_dependent_performance.pdf) ·
[Paired adaptation figure](../figures/stage2/fig02_adaptation_across_scales.pdf)

## RQ3 · Do frequency losses recover the missing coefficients?

{loss_conclusions}

Spatial L1 retained the highest mean PSNR and lowest mean HFEN. The
mean reductions in complex error from the added losses were small,
with {sum(d > 0 for d in rq3['wavelet']['hf_complex_error'])}/8 targets improving with Haar and
{sum(d > 0 for d in rq3['fourier']['hf_complex_error'])}/8 with Fourier. The added losses
raised mean missing-band energy. Across these metrics, increasing the
energy and reducing complex coefficient error gave limited spatial benefit.

The reference comparison uses an R-axis FFT on the native physical grid,
a common Tukey window and an intensity scale obtained from each subject's
r=2 LR alone. Cutoffs are approximately 0.208 cycles/mm at r=2 and 0.104
cycles/mm at r=4. The missing-band error measures coefficient mismatch
including phase, and the energy ratio indicates amplitude recovery.
Windowing and the r=4 native crop can leak power across the ideal cutoff.

The original four strategies give the following subject means. Residual
cosine measures alignment to the true HR-minus-Sinc residual inside the
RQ1 mask. Sinc's own prediction residual is zero.

{spectral_summary}

Each learned strategy reduced missing-band complex error versus Sinc on
average at both scales. Even Adapted retained only a small fraction of
reference missing-band energy, and its relative complex error remained
close to one. The spectra and error maps support partial recovery
with substantial remaining attenuation and local error.

Remedios et al. found generally limited gains when evaluating individual
frequency components. This Stage 2 comparison holds source initialization
and the acquisition model fixed. It uses anisotropic IXI-T1 references and
simulated 3D Rect × Fermi degradation, while the 2024 study used isotropic
OASIS-3 references and a separate through-plane thickness and gap model.
Coefficient and boundary implementation differences also limit numerical
comparisons. [Remedios et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613508/)

[RQ3 report](RQ3_REPORT.md) · [Frequency-loss figure](../figures/stage2/fig03_frequency_loss_comparison.pdf) ·
[Spectral figure](../figures/stage2/fig04_spectral_recovery.pdf) ·
[Convergence and compute](../figures/stage2/fig06_convergence_and_cost.pdf)

## Interpretation and scope

The paired effects and controlled loss comparison are suitable as
simulation results in the course paper. The spectral profiles, residual
decomposition and selected axial crops are exploratory mechanism analyses.
The selection rules are r=4 median and minimum PSNR adaptation gain plus
the r=2 largest increase in missing-band complex error for an added loss.
Figure 5 crops are generated locally under `figures/stage2/qualitative/`.
They use matched physical coordinates, grey ranges and shared error scales.
The protocol supports no clinical safety inference or convergence claim
beyond the matched 2,000-step target budget.

Completed **{completed} new GPU fits**, using **{fit_seconds / 60:.1f} minutes**
of measured fit time including internal validation and resume checkpoint
overhead on the RTX 2080 Ti with PyTorch 2.7.1+cu118. The budget counts
33 formal fits and 10 development fits.
{failure_text} With the 45-fit ceiling, neither an additional r=4 loss
matrix nor r=6 was part of the completed runs.

## Reproduction and traceability

From the repository root with the same Miniconda environment and local
RQ1 checkpoints and prepared volumes:

```powershell
python -m empirical_study.scripts.prepare_stage2
python -m unittest discover -s empirical_study/tests -v
python -m empirical_study.scripts.run_rq2_scale
python -m empirical_study.scripts.run_rq3_loss
python -m empirical_study.scripts.analyze_frequency
python -m empirical_study.scripts.generate_stage2_figures
python -m empirical_study.scripts.report_stage2
```

[Protocol](STAGE2_PROTOCOL.md) · [Registry](../results/stage2_experiment_registry.csv) ·
[Frequency metrics](../results/frequency_metrics.csv) ·
[Frequency profiles](../results/frequency_profiles.csv) ·
[Figure and configuration index](STAGE2_FIGURES.md)
"""
    (REPORTS / "STAGE2_REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq2-only", action="store_true")
    args = parser.parse_args()
    fits, failures = result_registry()
    delta, adapt_r4 = rq2_report()
    if not args.rq2_only:
        stage_report(delta, adapt_r4, rq3_report(), fits, failures)


if __name__ == "__main__":
    main()
