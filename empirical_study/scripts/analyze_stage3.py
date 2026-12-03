"""Summarize the frozen Stage 3 cohort at the participant level."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import write_csv
from empirical_study.scripts.stage2_common import LOGS, RESULTS, read_csv

METRICS = ("psnr", "ssim", "mae", "gradient_mae", "hfen", "hf_complex_error",
           "hf_energy_ratio", "hf_real_coherence", "residual_cosine",
           "target_training_time", "inference_time", "model_inference_time", "peak_gpu_memory",
           "training_peak_gpu_memory", "inference_peak_gpu_memory", "parameter_count",
           "conv_macs_per_pixel")
QUALITY = METRICS[:9]
HIGHER_IS_BETTER = {"psnr", "ssim", "hf_real_coherence", "residual_cosine"}
CONDITIONS = ("no_gap", "with_gap")
CONTRASTS = {"RQ4": (("legacy", "sinc"), ("matched", "sinc"), ("matched", "legacy")),
             "RQ5": (("wdsr", "matched"), ("wdsr", "sinc"))}


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"], row["method"]].append(row)
    stats = []
    for (condition, method), records in sorted(grouped.items()):
        for metric in METRICS:
            values = np.array([float(row[metric]) for row in records])
            stats.append({"condition": condition, "method": method, "metric": metric, "n": len(values),
                          "mean": values.mean(), "sd": values.std(ddof=1), "median": np.median(values),
                          "min": values.min(), "max": values.max()})
    return stats


def compare(rows, contrasts):
    by = {(r["condition"], r["subject_id"], r["method"]): r for r in rows}
    subjects = sorted({r["subject_id"] for r in rows})
    individual, combined = [], []

    def summarize(condition, comparison, metric, change):
        vals = np.array(change)
        sd = vals.std(ddof=1)
        direction = "raw increase" if metric == "hf_energy_ratio" else "positive is improvement"
        worst = subjects[int(np.argmin(vals))]
        combined.append({"condition": condition, "contrast": comparison, "metric": metric,
                         "direction": direction, "n": len(vals), "mean_change": vals.mean(),
                         "sd": sd, "median": np.median(vals), "min": vals.min(), "max": vals.max(),
                         "positive": int(np.count_nonzero(vals > 0)), "ties": int(np.count_nonzero(vals == 0)),
                         "negative": int(np.count_nonzero(vals < 0)), "minimum_subject_id": worst,
                         "worst_subject_id": worst if metric != "hf_energy_ratio" else "",
                         "cohen_dz": vals.mean() / sd if sd > 0 else "",
                         "wilcoxon_p": wilcoxon(vals).pvalue if np.any(vals) else ""})
        individual.extend({"condition": condition, "contrast": comparison, "metric": metric,
                           "subject_id": participant, "signed_change": val, "direction": direction}
                          for participant, val in zip(subjects, vals))

    for method, baseline in contrasts:
        comparison = f"{method} - {baseline}"
        for metric in (*QUALITY, "target_training_time", "inference_time", "peak_gpu_memory"):
            # Costs and errors use baseline minus method. Energy is an unsigned target concept.
            sign = 1 if metric in HIGHER_IS_BETTER or metric == "hf_energy_ratio" else -1
            gains = {
                condition: [sign * (float(by[condition, s, method][metric]) -
                                    float(by[condition, s, baseline][metric])) for s in subjects]
                for condition in CONDITIONS
            }
            for condition, values in gains.items():
                summarize(condition, comparison, metric, values)
            summarize("with_gap_minus_no_gap", comparison, metric,
                      [b - a for a, b in zip(gains["no_gap"], gains["with_gap"])])
    return combined, individual


def registry(rows):
    data = {}
    for path in sorted(LOGS.glob("s3_*")):
        origin = path / "stage3_origin.json"
        meta = path / "meta.json"
        if origin.exists():
            spec = rq.read_json(origin)
            fit = rq.read_json(meta) if meta.exists() else {}
            data[spec["run_id"]] = {
                **spec, "target_training_time": fit.get("train_seconds", ""),
                "training_peak_gpu_memory": fit.get("peak_gpu_mb", ""),
                "init_weights_sha256": fit.get("init_weights_sha256", ""),
                "checkpoint_sha256": fit.get("checkpoint_best_sha256", ""),
                "checkpoint_path": fit.get("checkpoint_best", ""),
                "status": fit.get("status", "incomplete"),
                "log_path": (meta if fit else origin).relative_to(rq.PROJECT_ROOT).as_posix(),
                "record": "fit",
            }
        for failed in path.glob("failure_*.json"):
            failure = rq.read_json(failed)
            data[failure["attempt_id"]] = {
                "run_id": failure["attempt_id"], "parent_run_id": failure["run_id"],
                "subject_id": failure["subject"], "method": failure["role"], "status": failure["status"],
                "failure_reason": failure["error"], "record": "failure",
                "log_path": failed.relative_to(rq.PROJECT_ROOT).as_posix(),
            }
    for row in rows:
        ident = row["run_id"]
        entry = data.get(ident, {})
        data[ident] = {**entry, **row, "record": "fit + evaluation" if entry else "evaluation"}
    fields = dict.fromkeys(k for row in data.values() for k in row)
    write_csv(RESULTS / "stage3_experiment_registry.csv",
              [{k: row.get(k, "") for k in fields} for row in data.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq4-only", action="store_true")
    args = parser.parse_args()
    key = lambda row: (row["condition"], row["subject_id"], row["method"])
    unified, profiles, development = {}, {}, []
    spectral_fields = ("subject_id", "condition", "method", "run_id", "nyquist_cycles_mm", "hf_complex_error",
                       "hf_magnitude_error", "hf_energy_ratio", "hf_energy_relative_error", "hf_real_coherence",
                       "observed_complex_error", "residual_energy", "residual_alignment", "residual_cosine",
                       "mse_delta_vs_sinc")
    for question in ("RQ4",) if args.rq4_only else ("RQ4", "RQ5"):
        rows = read_csv(RESULTS / f"{question}_per_subject.csv")
        if len(rows) != 48 or len({key(row) for row in rows}) != 48:
            raise ValueError(f"{question} requires 48 distinct subject-condition-arm evaluations")
        for row in rows:
            if key(row) in unified and unified[key(row)] != row:
                raise ValueError("Reused RQ4 observations changed in the RQ5 results")
            unified[key(row)] = row
        summary, within = compare(rows, CONTRASTS[question])
        for field, values in (("summary", aggregate(rows)), ("paired_comparison", summary),
                              ("paired_differences", within)):
            write_csv(RESULTS / f"{question}_{field}.csv", values)
        for row in read_csv(RESULTS / f"{question}_spectral_profiles.csv"):
            profiles[(*key(row), row["frequency_cycles_mm"])] = row
        development.extend(read_csv(RESULTS / f"{question}_stage3_pilot.csv"))
    write_csv(RESULTS / "stage3_per_subject.csv", sorted(unified.values(), key=key))
    write_csv(RESULTS / "stage3_spectral_metrics.csv",
              [{field: row[field] for field in spectral_fields} for row in sorted(unified.values(), key=key)])
    write_csv(RESULTS / "stage3_spectral_profiles.csv", list(profiles.values()))
    registry([*development, *unified.values()])
    print(f"Stage 3: {len(unified)} unique formal reconstructions, {len(development)} pilot evaluations.")


if __name__ == "__main__":
    main()
