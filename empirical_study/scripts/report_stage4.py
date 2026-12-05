"""Write the Stage 4 reports from observed measurements and the run matrix."""

import argparse
import subprocess
from collections import Counter

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_stage4 import TIMING_EXCLUSIONS
from empirical_study.scripts.figures_stage4 import LABELS
from empirical_study.scripts.prepare_stage4 import BASELINE, MANIFEST, RESULTS
from empirical_study.scripts.stage2_common import LOGS, read_csv
from empirical_study.scripts.stage4_plan import LOCK, MATRIX, sha

REPORTS = rq.STUDY_ROOT / "reports"
QUESTIONS = {
    "RQ1": "Learning strategy",
    "RQ2": "Scale and incremental adaptation",
    "RQ3": "Frequency-domain loss",
    "RQ4": "Acquisition-model matching",
    "RQ5": "Backbone and efficiency",
}


def effect(row, digits=3):
    if not int(row["n"]):
        return "Pending"
    m, low, high = (float(row[k]) for k in ("mean", "mean_ci_low", "mean_ci_high"))
    return f"{m:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}] (n={row['n']})"


def pvalue(value):
    return f"{float(value):.4g}" if value != "" else "—"


def comparison_name(name):
    names = {"r2_scratch_sinc": "Scratch − Sinc", "r2_frozen_sinc": "Frozen − Sinc"}
    return LABELS.get(name, names.get(name, name.replace("_", " ")))


def main_rows(data):
    return [r for r in data if r["primary"] == "True" and r["cohort"] == "original"]


def primary_table(data):
    result = [
        "| Question | PSNR contrast | Original 8 | New 24 | Combined 32 | New Holm p | New ↑/≈/↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    index = {(r["cohort"], r["contrast"]): r for r in data if r["primary"] == "True"}
    for original in main_rows(data):
        name = original["contrast"]
        new, combined = [index[cohort, name] for cohort in ("new", "combined")]
        directions = "/".join(new[k] for k in ("improved", "tied", "declined"))
        result.append(f"| {original['question']} | {comparison_name(name)} | {effect(original)} | "
                      f"{effect(new)} | {effect(combined)} | {pvalue(new['holm_p'])} | {directions} |")
    return result


def contextualize(original, new):
    n = int(new["n"])
    if not n:
        return "New pairs are pending."
    historical_mean, mean, low, high = (float(x) for x in
                                         (original["mean"], new["mean"], new["mean_ci_low"], new["mean_ci_high"]))
    same_direction = (mean >= 0) == (historical_mean >= 0)
    direction = "same direction" if same_direction else "opposite direction"
    precision = ("its interval spans zero" if low <= 0 <= high else
                 f"its interval lies {'above' if low > 0 else 'below'} zero")
    shift = mean - historical_mean
    return f"The new mean was in the {direction} ({shift:+.3f} dB change from the original mean) and {precision}."


def question_results(data, methods):
    out = []
    index = {(r["cohort"], r["contrast"], r["metric"]): r for r in data}
    method_index = {(r["cohort"], r["cell"], r["method"], r["metric"]): r for r in methods}
    for question, title in QUESTIONS.items():
        out.extend([f"## {question} · {title}", ""])
        for original in [r for r in main_rows(data) if r["question"] == question]:
            key = original["contrast"]
            new, combined = (index[c, key, "psnr"] for c in ("new", "combined"))
            support = []
            for metric in ("ssim", "hfen", "hf_complex_error"):
                endpoint = index["new", key, metric]
                support.append(f"{metric.upper() if metric != 'hf_complex_error' else 'missing-band complex error'} "
                               f"{effect(endpoint, 4)}")
            centers = ", ".join(f"{base} {effect(index[f'new_{base}', key, 'psnr'])}"
                                for base in ("HH", "Guys", "IOP")
                                if ("new_" + base, key, "psnr") in index)
            out.append(
                f"- **{comparison_name(key)}.** Mean PSNR was {effect(original)} dB in the original cohort, "
                f"{effect(new)} dB in the new cohort, and {effect(combined)} dB combined. "
                f"{contextualize(original, new)} "
                f"New auxiliary effects were {', '.join(support)}. "
                f"Exploratory center estimates in dB were {centers}."
            )
        out.append("")
        if question == "RQ1":
            for key in ("r2_scratch_sinc", "r2_frozen_sinc"):
                out.append(f"- {comparison_name(key)} changed mean PSNR by "
                           f"{effect(index['new', key, 'psnr'])} dB in the new cohort.")
            out.extend(["", "Adapted and Scratch had the same target budget and selection criterion. "
                        "The source checkpoint was fixed before validation.", ""])
        elif question == "RQ2":
            out.extend([
                f"At r=4, Adapted − Frozen was {effect(index['new', 'r4_adapted_frozen', 'psnr'])} dB "
                "in the new cohort. "
                "The interaction measures the change of the paired benefit within each person, "
                "with the original reflected working-grid treatment at r=4.", "",
            ])
        elif question == "RQ3":
            out.extend(["The paired spectral error uses complex coefficients above the observation cutoff. "
                        "The energy ratio and its error are separate summaries. A change in amplitude alone "
                        "does not establish recovery of reference structure.", ""])
        elif question == "RQ4":
            out.extend(["| Condition | Method versus Sinc | New mean PSNR difference, 95% CI | Below Sinc |",
                        "|---|---|---:|---:|"])
            for condition, caption in (("no_gap", "No Gap"), ("with_gap", "With Gap")):
                for method in ("legacy", "matched"):
                    row = index["new", f"{condition}_{method}_sinc", "psnr"]
                    out.append(f"| {caption} | {method.capitalize()} | {effect(row)} | {row['declined']}/{row['n']} |")
            out.extend(["", "The settings use a known Gaussian acquisition and fixed sample centers. "
                        "The model-matching intervention changes how training pairs are generated.", ""])
        else:
            out.extend(["| Cohort | Condition | Backbone | Parameters | Conv MACs/pixel | Fit s | "
                        "Inference s | Fit peak MiB | Inference peak MiB |",
                        "|---|---|---|---:|---:|---:|---:|---:|---:|"])
            fields = ("parameter_count", "conv_macs_per_pixel", "target_training_time", "inference_time",
                      "training_peak_gpu_memory", "inference_peak_gpu_memory")
            for cohort in ("original", "new"):
                for cell in ("no_gap", "with_gap"):
                    for method, label in (("matched", "EDSR"), ("wdsr", "WDSR-B inspired")):
                        numeric = [method_index[cohort, cell, method, metric]["mean"] for metric in fields]
                        values = [f"{float(v):,.{0 if i < 2 else 2}f}" if v != "" else "—"
                                  for i, v in enumerate(numeric)]
                        out.append(f"| {cohort.capitalize()} | {cell.replace('_', ' ')} | {label} | "
                                   + " | ".join(values) + " |")
            out.extend(["", "Inference includes the shared Sinc step. Workstation sleep interrupted "
                        "the N14 With Gap Matched fit. A checkpoint I/O error interrupted the N20 "
                        "No Gap WDSR fit. Each affected fit is excluded from the fit-time "
                        "comparison together with its paired arm. Completed accuracy, inference and "
                        "memory measurements remain eligible. The participant table preserves the raw "
                        "fit durations. The comparison applies to the same-grid residual-block "
                        "substitution tested here. [Run incidents](STAGE4_PROTOCOL.md#timing-incident)", ""])
            for cell, label in (("no_gap", "No Gap"), ("with_gap", "With Gap")):
                key = f"{cell}_wdsr_edsr"
                estimates = [effect(index["new", key, metric], 2) for metric in
                             ("target_training_time", "inference_time", "training_peak_gpu_memory")]
                out.append(f"- In {label}, new-cohort WDSR minus EDSR cost differences were "
                           f"{estimates[0]} s for fitting, {estimates[1]} s for inference and "
                           f"{estimates[2]} MiB for peak fit allocation.")
            out.append("")
    return out


def source_report(data, manifest, matrix):
    centers = {r["subject_id"]: r["center"] for r in manifest if r["cohort"] == "source"}
    index = {(r["source"], r["contrast"], r["metric"]): r for r in data}
    lines = [
        "# RQ1 supplement · Source subject sensitivity", "",
        "The same 12 frozen targets, four from each center, are paired across three fixed "
        "pretraining sources. Sinc and Scratch are common controls. The analysis estimates "
        "uncertainty by resampling targets.", "",
        "| Source | Center | Frozen mean PSNR | Adapted mean PSNR | Adapted − Frozen PSNR | "
        "Adapted − Scratch PSNR | Positive adaptation pairs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for source, center in centers.items():
        stats = [index[source, arm, "psnr"] for arm in ("frozen_absolute", "adapted_absolute",
                                                         "adapted_frozen", "adapted_scratch")]
        before, after = [f"{float(s['mean']):.3f} (n={s['n']})" if s["mean"] != "" else "Pending"
                         for s in stats[:2]]
        lines.append(f"| {source} | {center} | {before} | {after} | {effect(stats[2])} | "
                     f"{effect(stats[3])} | {stats[2]['improved']}/{stats[2]['n']} |")
    lines.extend(["", "## Across-source effects within targets", "",
                  "| Metric | Three-source mean Adapted − Frozen | Frozen range minus Adapted range |",
                  "|---|---:|---:|"])
    for metric in ("psnr", "ssim", "hfen"):
        first = index["three-source participant means", "adapted_frozen", metric]
        second = index["three-source participant ranges", "range_reduction", metric]
        lines.append(f"| {metric.upper()} | {effect(first, 4)} | {effect(second, 4)} |")
    psnr_ranges = index["three-source participant ranges", "range_reduction", "psnr"]
    if int(psnr_ranges["n"]):
        lines.extend(["",
                      f"Adaptation narrowed the three-source PSNR range for {psnr_ranges['improved']} of "
                      f"{psnr_ranges['n']} paired targets. The range was tied for {psnr_ranges['tied']} and "
                      f"widened for {psnr_ranges['declined']}."])
    counts = Counter(r["status"] for r in matrix if r["cohort"] == "supplement")
    lines.extend(["", "A positive range reduction indicates lower dependence on the source among "
                  "these three checkpoints for the same target. Extrapolation to different sources "
                  "or datasets requires broader validation.", "",
                  f"The supplemental matrix contains {counts['completed']} completed additional cells "
                  f"(including source fits), {counts['failed']} failures and {counts['planned']} still planned. "
                  "It references the 24 matching Source A evaluations in the main matrix.", "",
                  "[Participant results](../results/stage4_source_sensitivity.csv) · "
                  "[Paired summaries](../results/stage4_source_statistics.csv) · "
                  "[Per-target ranges](../results/stage4_source_ranges.csv)", ""])
    return lines


def source_summary(stats):
    index = {(r["source"], r["contrast"]): r for r in stats if r["metric"] == "psnr"}
    per_source = " and ".join(
        f"{effect(index[alias, 'adapted_frozen'])} for Source {alias}"
        for alias in ("A", "B", "C")
    )
    spread = index["three-source participant ranges", "range_reduction"]
    return [
        "## Source sensitivity supplement", "",
        f"The mean paired Adapted − Frozen PSNR differences in dB were {per_source}. "
        f"The mean reduction in the within-target three-source PSNR range was {effect(spread)} dB. "
        "Both analyses use the same targets across the fixed sources."
        " [Source sensitivity report](SOURCE_SENSITIVITY_REPORT.md)", "",
    ]


def discuss_validation(stats):
    new = {(r["contrast"], r["metric"]): r for r in stats if r["cohort"] == "new"}
    values = [new[c, "psnr"] for c in ("r2_adapted_frozen", "r2_adapted_scratch",
                                       "scale_interaction", "with_gap_wdsr_edsr")]
    if any(int(row["n"]) != 24 for row in values):
        return []
    adaptation, prior, scale, backbone = values
    return [
        "## Discussion", "",
        f"Adaptation improved PSNR over the frozen source in {adaptation['improved']}/24 subjects and "
        f"over same-budget Scratch in {prior['improved']}/24. Some targets gained less from the single "
        "pretraining source. This result supports retaining both frozen and scratch controls.", "",
        f"The incremental adaptation benefit at r=4 exceeded its r=2 value in {scale['improved']}/24 "
        "subjects. Several larger positive changes shifted the mean interaction above zero, reversing "
        "the direction of the original mean. The validation interval spans zero, leaving the mean "
        "scale dependence uncertain. The exploratory site estimates were positive in IOP and "
        "negative in HH and Guys.", "",
        "Both frequency losses produced small, mixed PSNR differences. The missing-band complex error "
        "intervals span zero for both loss comparisons. Larger missing-band energy alone cannot resolve "
        "whether the predicted coefficients recover reference detail.", "",
        "Acquisition matching improved PSNR and above-Nyquist complex error across the full validation "
        "cohort in both Gaussian settings. The gap amplified the mean PSNR and HFEN benefits. The mean "
        "SSIM and complex-error benefits were larger without a gap. In the With Gap condition, most "
        "Legacy reconstructions fell below the Sinc PSNR, and all Matched reconstructions exceeded it.", "",
        f"WDSR fell below EDSR PSNR in {backbone['declined']}/24 With Gap comparisons. The small "
        "mean With Gap PSNR difference has a percentile interval spanning zero, and the Wilcoxon test "
        "uses signed ranks. WDSR required more memory and time at both acquisition settings. Its "
        "small No Gap PSNR increase accompanied a mean decrease in SSIM and an increase in missing-band "
        "complex error. The measured trade-off supports matched EDSR as the baseline for this study.", "",
    ]


def write(path, lines):
    target = REPORTS / path
    temp = target.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    matrix, manifest = read_csv(MATRIX), read_csv(MANIFEST)
    if not args.partial and any(r["status"] in ("planned", "running") for r in matrix):
        parser.error("Stage 4 still has unattempted cells. Use --partial for an interim report.")
    suffix = "_partial" if args.partial else ""
    stats, methods, sources = [
        read_csv(RESULTS / f"stage4_{name}{suffix}.csv")
        for name in ("paired_statistics", "method_summary", "source_statistics")
    ]
    counts = Counter((r["cohort"], r["status"]) for r in matrix)
    finished_fits = [r for r in matrix if r["status"] == "completed" and int(r["steps"])]
    excluded_timing = {r["matrix_id"] for r in read_csv(TIMING_EXCLUSIONS)}
    fit_hours = sum(rq.read_json(LOGS / r["run_id"] / "meta.json")["train_seconds"]
                    for r in finished_fits if r["matrix_id"] not in excluded_timing) / 3600
    raw_pitches = []
    for row in manifest:
        if row["cohort"] == "new":
            r_axis = next(i for i, axis in enumerate(row["orientation"]) if axis in ("R", "L"))
            raw_pitches.append(float(row["spacing_mm"].split("x")[r_axis]))
    hardware = "RTX 2080 Ti, PyTorch 2.7.1+cu118"
    pitch_min, pitch_max = f"{min(raw_pitches):.3f}", f"{max(raw_pitches):.3f}"
    pitch_text = (f"was {pitch_min} mm to three decimals" if pitch_min == pitch_max
                  else f"ranged from {pitch_min} to {pitch_max} mm")
    intro = [
        "The 24-person validation cohort has eight subjects per IXI center. The eight original "
        "Stage 1–3 test subjects provide the exploratory comparison. Their combined sample "
        "provides a descriptive estimate of precision and effect size.", "",
        f"Native right–left voxel spacing in the validation cohort {pitch_text}. "
        "The acquisitions scale with the native right–left pitch as prescribed by the historical protocols.", "",
        f"The new matrix has {counts['new', 'completed']}/432 completed method evaluations, "
        f"{counts['new', 'failed']} unresolved failures, and {counts['new', 'planned']} still planned. "
        f"Across the new cohort and supplement, {len(finished_fits)} GPU fits have completed on {hardware}, "
        f"with {fit_hours:.2f} hours of recorded fit wall time after excluding the affected timing pairs. "
        f"The protocol lock is `{sha(rq.read_json(LOCK))}`.", "",
        "The table gives mean raw PSNR differences in dB with 95% participant bootstrap CIs. "
        "The Holm p values refer to the ten primary contrasts in the new cohort.", "",
    ]
    table = primary_table(stats)
    details = question_results(stats, methods)
    limitations = [
        "## Limitations", "",
        "The sample sizes reflect a practical study budget. Uncertain small effects remain "
        "compatible with both improvement and deterioration. A small p value indicates "
        "evidence against a zero paired shift under the test assumptions. Clinical importance "
        "and equivalence were outside the prespecified analysis. The native IXI-T1 reference "
        "is anisotropic, and all acquisitions were simulated. Small center subgroups are "
        "descriptive. Real clinical slice profiles and full ECLARE performance require "
        "separate validation.", "",
        "[Frozen protocol](STAGE4_PROTOCOL.md) · [Subject manifest](../results/stage4_subject_manifest.csv) · "
        "[Run matrix](../results/stage4_run_matrix.csv) · [Figure index](STAGE4_FIGURES.md)", "",
    ]
    appendix = [
        "## Data and statistics", "",
        f"[Per-participant measurements](../results/stage4_subject_metrics{suffix}.csv) · "
        f"[Method summaries](../results/stage4_method_summary{suffix}.csv) · "
        f"[Paired differences](../results/stage4_paired_differences{suffix}.csv) · "
        f"[Statistics and p values](../results/stage4_paired_statistics{suffix}.csv) · "
        f"[Source sensitivity](SOURCE_SENSITIVITY_REPORT{suffix}.md)", "",
    ]
    failures = [r for r in matrix if r["status"] == "failed"]
    if failures:
        appendix.extend(["## Recorded failures", "", *[
            f"- `{r['matrix_id']}` — {r['failure']}" for r in failures
        ], ""])
    source_lines = source_report(sources, manifest, matrix)
    if args.partial:
        for i, line in enumerate(source_lines):
            source_lines[i] = line.replace(".csv)", "_partial.csv)")
    heading = "# Stage 4 · Independent IXI-T1 validation" + (" (interim)" if args.partial else "")
    discussion = [] if args.partial else discuss_validation(stats)
    supplement = [] if args.partial else source_summary(sources)
    write(f"STAGE4_REPORT{suffix}.md",
          [heading, "", *intro, *table, "", *details, *discussion, *supplement, *appendix, *limitations])
    write(f"SOURCE_SENSITIVITY_REPORT{suffix}.md", source_lines)
    if not args.partial:
        previous = subprocess.check_output(
            ["git", "show", f"{BASELINE}:empirical_study/reports/EMPIRICAL_STUDY_FINAL_REPORT.md"],
            cwd=rq.PROJECT_ROOT,
        ).decode("utf-8")
        write("EMPIRICAL_STUDY_STAGE3_REPORT.md", previous.splitlines())
        validation = {r["contrast"]: r for r in stats if r["cohort"] == "new" and r["primary"] == "True"}
        write("EMPIRICAL_STUDY_FINAL_REPORT.md", [
            "# Learning from the Image Itself",
            "## An Empirical Study of Self-Supervised MRI Super-Resolution", "",
            "### Abstract", "",
            "We assessed self-supervised MRI super-resolution under five controlled comparisons. "
            "Eight original IXI-T1 scans served as the exploratory cohort, followed by independent "
            "validation on 24 scans drawn from three acquisition centers. Relative to frozen source "
            f"weights, target adaptation changed mean PSNR by {effect(validation['r2_adapted_frozen'])} dB. "
            "Matching the training acquisition to the simulated physical profile changed PSNR by "
            f"{effect(validation['no_gap_matched_legacy'])} dB without a gap and "
            f"{effect(validation['with_gap_matched_legacy'])} dB with a gap. "
            "The same-grid WDSR residual-block substitution changed PSNR by "
            f"{effect(validation['no_gap_wdsr_edsr'])} and {effect(validation['with_gap_wdsr_edsr'])} dB, "
            "respectively. Intervals are 95% subject-bootstrap intervals.", "",
            "### Methods and primary results", "", *intro, *table, "",
            "The learning comparisons use the original subject-specific training methods and "
            "fixed budgets. The physical acquisition comparisons use known Gaussian profiles. "
            "The backbone comparison isolates a residual-block substitution on the same grid.", "",
            *details, *discussion, *supplement, *appendix, *limitations,
            "[Stage 1–3 report archive](EMPIRICAL_STUDY_STAGE3_REPORT.md) · "
            "[Source-subject supplement](SOURCE_SENSITIVITY_REPORT.md) · "
            "[Detailed Stage 4 report](STAGE4_REPORT.md)", "",
        ])
    print(f"Stage 4 reports generated{suffix}.")


if __name__ == "__main__":
    main()
