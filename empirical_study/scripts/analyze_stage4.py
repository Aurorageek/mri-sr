"""Build paired, participant-level tables from durable Stage 4 evaluations."""

import argparse
import hashlib
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, rankdata, wilcoxon

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import METRICS, write_csv
from empirical_study.scripts.prepare_stage4 import MANIFEST, RESULTS, SPLIT
from empirical_study.scripts.run_stage4 import result_path
from empirical_study.scripts.stage2_common import read_csv
from empirical_study.scripts.stage4_plan import LOCK, MATRIX, historical

LOWER = {
    "hfen", "hf_complex_error", "hf_energy_relative_error", "target_training_time",
    "model_inference_time", "inference_time", "training_peak_gpu_memory", "inference_peak_gpu_memory",
}
COSTS = ("target_training_time", "model_inference_time", "sinc_time", "inference_time",
         "training_peak_gpu_memory", "inference_peak_gpu_memory", "parameter_count", "conv_macs_per_pixel")
SPECTRAL = ("hf_complex_error", "hf_magnitude_error", "hf_energy_ratio", "hf_energy_relative_error",
            "hf_real_coherence", "observed_complex_error")
MEASUREMENTS = (*METRICS, *SPECTRAL, *COSTS)
TIMING_EXCLUSIONS = RESULTS / "stage4_timing_exclusions.csv"


def measured_value(row, metric):
    if metric == "target_training_time" and row.get("fit_time_excluded", False):
        return ""
    return row.get(metric, "")


def describe(values):
    x = np.asarray(values, dtype=float)
    if not x.size:
        return {"n": 0, "mean": "", "sd": "", "median": "", "q1": "", "q3": ""}
    low, mid, high = np.quantile(x, [0.25, 0.5, 0.75])
    return {"n": len(x), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else "",
            "median": mid, "q1": low, "q3": high}


def paired(values, metric, lock, label):
    x = np.asarray(values, dtype=float)
    tolerance = lock["ties"].get(metric, 1e-8)
    oriented = x * (-1 if metric in LOWER else 1)
    desc = describe(x)
    result = {
        **desc, "mean_ci_low": "", "mean_ci_high": "", "median_ci_low": "", "median_ci_high": "",
        "n_nonzero": 0, "wilcoxon_p": "", "sign_p": "", "rank_biserial": "",
        "improved": int((oriented > tolerance).sum()), "tied": int((abs(oriented) <= tolerance).sum()),
        "declined": int((oriented < -tolerance).sum()), "tie_tolerance": tolerance,
        "holm_p": "",
    }
    if not x.size:
        return result
    seed = lock["bootstrap_seed"] + int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    samples = x[rng.integers(0, x.size, size=(lock["bootstrap_draws"], x.size))]
    mean_low, mean_high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    median_low, median_high = np.quantile(np.median(samples, axis=1), [0.025, 0.975])
    result.update(mean_ci_low=mean_low, mean_ci_high=mean_high,
                  median_ci_low=median_low, median_ci_high=median_high)
    rounded = oriented.round(12)
    scores = rounded[rounded != 0]
    if scores.size:
        ranks = rankdata(abs(scores), method="average")
        positives = int((scores > 0).sum())
        result.update(n_nonzero=len(scores),
                      wilcoxon_p=float(wilcoxon(rounded, zero_method="wilcox", method="auto").pvalue),
                      sign_p=float(binomtest(positives, len(scores)).pvalue),
                      rank_biserial=float(np.dot(ranks, np.sign(scores)) / ranks.sum()))
    return result


def holm(rows):
    family = sorted(rows, key=lambda row: 1.0 if row["wilcoxon_p"] == "" else row["wilcoxon_p"])
    previous = 0
    for index, row in enumerate(family):
        if row["wilcoxon_p"] == "":
            continue
        previous = min(1.0, max(previous, (len(family) - index) * float(row["wilcoxon_p"])))
        row["holm_p"] = previous


def load_metrics():
    matrix = read_csv(MATRIX)
    local = rq.read_json(SPLIT)
    history, _ = historical()
    centers = {r["subject_id"]: r["center"] for r in read_csv(MANIFEST)}
    excluded_timing = {r["matrix_id"] for r in read_csv(TIMING_EXCLUSIONS)}
    main, extra = {}, {}
    for row in matrix:
        alias, cell, method = (row[key] for key in ("subject_id", "cell", "method"))
        key = alias, cell, method
        if row["cohort"] == "original":
            raw = history[local["subjects"][alias], cell, method]
        elif row["status"] == "completed" and method != "source":
            raw = rq.read_json(result_path(row))["metrics"]
        else:
            continue
        clean = {**{k: row[k] for k in ("cohort", "subject_id", "cell", "method", "source",
                                         "questions", "run_id", "steps", "seed", "matrix_id")},
                 "center": centers[alias], "protocol_config_id": raw.get("config_id", ""),
                 "fit_time_excluded": row["matrix_id"] in excluded_timing,
                 **{k: raw.get(k, "") for k in (
                     "observation_sha256", "input_sha256", "checkpoint_sha256", "reconstruction_sha256")},
                 **{k: float(raw[k]) if raw.get(k, "") != "" else "" for k in MEASUREMENTS}}
        for metric in METRICS:
            if clean[metric] == "" or not np.isfinite(clean[metric]):
                raise ValueError(f"Invalid completed measurement {key}/{metric}")
        if row["cohort"] == "supplement":
            extra[alias, row["source"], method] = clean
        else:
            main[key] = clean
    return main, extra


def analysis(main, lock):
    cohorts = {"original": sorted({k[0] for k, r in main.items() if r["cohort"] == "original"}),
               "new": sorted({k[0] for k, r in main.items() if r["cohort"] == "new"})}
    cohorts["combined"] = cohorts["original"] + cohorts["new"]
    for center in ("HH", "Guys", "IOP"):
        cohorts[f"new_{center}"] = sorted({k[0] for k, r in main.items()
                                          if r["cohort"] == "new" and r["center"] == center})
    comparisons, differences, methods = [], [], []
    conditions = sorted({(k[1], k[2]) for k in main})
    for cohort, aliases in cohorts.items():
        for cell, method in conditions:
            rows = [main[key] for alias in aliases if (key := (alias, cell, method)) in main]
            for metric in (*lock["report_metrics"], *COSTS):
                summary = describe([value for row in rows if (value := measured_value(row, metric)) != ""])
                methods.append({"cohort": cohort, "cell": cell, "method": method, "metric": metric, **summary})
        for rq_name, contrast, terms, primary in lock["contrasts"]:
            paired_metrics = lock["report_metrics"]
            if rq_name == "RQ5":
                paired_metrics = [*paired_metrics, "target_training_time", "inference_time",
                                  "training_peak_gpu_memory", "inference_peak_gpu_memory"]
            for metric in paired_metrics:
                values = []
                for alias in aliases:
                    components = [measured_value(main.get((alias, cell, method), {}), metric)
                                  for cell, method, _ in terms]
                    if any(value == "" for value in components):
                        continue
                    ds = sum(value * sign for value, (_, _, sign) in zip(components, terms))
                    values.append(ds)
                    differences.append({"cohort": cohort, "subject_id": alias, "question": rq_name,
                                        "contrast": contrast, "metric": metric, "difference": ds})
                stats = paired(values, metric, lock, f"{cohort}/{contrast}/{metric}")
                comparisons.append({"cohort": cohort, "question": rq_name, "contrast": contrast, "metric": metric,
                                    "primary": primary and metric == "psnr", **stats})
    holm([r for r in comparisons if r["cohort"] == "new" and r["primary"]])
    return comparisons, differences, methods


def source_sensitivity(main, extra, lock):
    aliases = rq.read_json(SPLIT)["source_targets"]
    per_subject, summaries, spread = [], [], []
    for alias in aliases:
        for source in ("A", "B", "C"):
            for method in ("sinc", "scratch", "frozen", "adapted"):
                row = (main.get((alias, "r2", method)) if source == "A" or method in ("sinc", "scratch")
                       else extra.get((alias, source, method)))
                if row is not None:
                    per_subject.append({**row, "source_under_comparison": source})
    indexed = {(r["subject_id"], r["source_under_comparison"], r["method"]): r for r in per_subject}
    for metric in lock["report_metrics"]:
        for comparison, method, baseline in (("adapted_frozen", "adapted", "frozen"),
                                             ("adapted_scratch", "adapted", "scratch")):
            effects = defaultdict(list)
            for source in ("A", "B", "C"):
                values = []
                for alias in aliases:
                    first = indexed.get((alias, source, method), {}).get(metric, "")
                    second = indexed.get((alias, source, baseline), {}).get(metric, "")
                    if first != "" and second != "":
                        effects[alias].append(first - second)
                        values.append(first - second)
                summaries.append({"source": source, "contrast": comparison, "metric": metric,
                                  **paired(values, metric, lock, f"source/{source}/{comparison}/{metric}")})
            values = [np.mean(values) for values in effects.values() if len(values) == 3]
            summaries.append({"source": "three-source participant means", "contrast": comparison, "metric": metric,
                              **paired(values, metric, lock, f"source/all/{comparison}/{metric}")})
        for source in ("A", "B", "C"):
            for method in ("frozen", "adapted"):
                scores = [indexed.get((alias, source, method), {}).get(metric, "") for alias in aliases]
                summaries.append({"source": source, "contrast": f"{method}_absolute", "metric": metric,
                                  **{k: "" for k in paired([], metric, lock, "unused")},
                                  **describe([score for score in scores if score != ""])})
        for alias in aliases:
            ranges = {}
            for method in ("frozen", "adapted"):
                scores = [indexed.get((alias, source, method), {}).get(metric, "") for source in ("A", "B", "C")]
                if all(score != "" for score in scores):
                    ranges[method] = max(scores) - min(scores)
            if len(ranges) == 2:
                spread.append({"subject_id": alias, "metric": metric, "frozen_range": ranges["frozen"],
                               "adapted_range": ranges["adapted"],
                               "range_reduction": ranges["frozen"] - ranges["adapted"]})
        summaries.append({"source": "three-source participant ranges", "contrast": "range_reduction", "metric": metric,
                          **paired([r["range_reduction"] for r in spread if r["metric"] == metric],
                                   "range_reduction", lock, f"source/range/{metric}")})
    return per_subject, summaries, spread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Write marked audit tables before matrix completion")
    args = parser.parse_args()
    matrix = read_csv(MATRIX)
    if not args.partial and any(r["status"] in ("planned", "running") for r in matrix):
        parser.error("Unattempted cells remain. Use --partial for an explicitly marked audit.")
    lock = rq.read_json(LOCK)
    main_rows, extra = load_metrics()
    comparisons, differences, methods = analysis(main_rows, lock)
    sources, source_stats, spread = source_sensitivity(main_rows, extra, lock)
    suffix = "_partial" if args.partial else ""
    for name, rows in (
        ("subject_metrics", list(main_rows.values())), ("paired_statistics", comparisons),
        ("paired_differences", differences), ("method_summary", methods),
        ("source_sensitivity", sources), ("source_statistics", source_stats), ("source_ranges", spread),
    ):
        if rows:
            write_csv(RESULTS / f"stage4_{name}{suffix}.csv", rows)
    print(f"Exported {len(main_rows)} primary matrix measurements and {len(extra)} supplemental measurements.")


if __name__ == "__main__":
    main()
