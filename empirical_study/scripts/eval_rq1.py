"""Evaluate the four RQ1 strategies on the frozen subject lists."""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch
from scipy import stats

from src.dataset import load_mri
from src.metrics import brain_mask, gradient_3d_mae, hfen, mae, psnr, ssim, through_plane_gradient_mae
from empirical_study.scripts.rq1_common import (
    PROJECT_ROOT, STUDY_ROOT, config_id, g_path_for, hr_path_for,
    load_config, measured_inference, per_subject_seed, project_path, read_json, record_failure,
    require_frozen, sha256_file, split_lists,
)
from empirical_study.scripts.train_rq1 import source_checkpoint

METHODS = ("sinc", "frozen", "adapted", "scratch")
LABELS = dict(zip(METHODS, ("Sinc", "Frozen", "Adapted", "Scratch")))
METRICS = ("psnr", "ssim", "mae", "gradient_mae", "gradient_3d_mae", "hfen")
HIGHER_IS_BETTER = {"psnr", "ssim"}
CONTRASTS = (
    ("frozen", "sinc"), ("adapted", "frozen"), ("scratch", "sinc"),
    ("adapted", "scratch"), ("adapted", "sinc"),
)
RESULTS = STUDY_ROOT / "results"


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def table_path(name, split, *, partial=False):
    suffix = "" if split == "test" else f"_{split}"
    if partial:
        suffix += "_partial"
    return RESULTS / f"RQ1_{name}{suffix}.csv"


def training_run_id(role, subject, steps, seed):
    return f"{role}_{subject}_s{steps}_seed{seed}"


def log_meta(run_id):
    return read_json(STUDY_ROOT / "logs" / run_id / "meta.json")


def check_meta(meta, cfg):
    if meta["config_id"] != config_id(cfg) or meta["status"] != "completed":
        raise ValueError(f"Run {meta['run_id']} does not match the active completed configuration")


def evaluate_reconstruction(ref, rec, mask, spacing, cfg):
    axis = cfg["data"]["through_plane_axis"]
    foreground = ref[mask]
    data_range = float(foreground.max() - foreground.min())
    # A 3D Sobel stencil returns 32 times the derivative of a unit ramp.
    gradient = through_plane_gradient_mae(ref, rec, mask, axis=axis, spacing=spacing[axis]) / 32
    return {
        "psnr": psnr(ref, rec, mask),
        "ssim": ssim(ref, rec, mask, data_range=data_range, win_size=cfg["evaluation"]["ssim_win_size"]),
        "mae": mae(ref, rec, mask),
        "gradient_mae": gradient,
        "gradient_3d_mae": gradient_3d_mae(ref, rec, mask, spacing=spacing),
        "hfen": hfen(ref, rec, mask, sigma=cfg["evaluation"]["hfen_sigma"]),
    }


def evaluate_subject(subject, cfg, device, steps, source):
    base_seed = cfg["training"]["seed"]
    seed = per_subject_seed(base_seed, subject)
    src_hash = source["checkpoint_best_sha256"]
    g_path = g_path_for(subject)
    acq = read_json(g_path.parent / "acquisition.json")
    if sha256_file(g_path) != acq["g_sha256"]:
        raise ValueError(f"Prepared input changed for {subject}")

    # First finish all inference, with no reference volume loaded.
    frozen_id = f"frozen_{subject}"
    frozen = log_meta(frozen_id)
    check_meta(frozen, cfg)
    if frozen["checkpoint_best_sha256"] != src_hash or not frozen["weights_unchanged"]:
        raise ValueError(f"Frozen checkpoint verification failed for {subject}")
    if frozen["g_sha256"] != acq["g_sha256"]:
        raise ValueError(f"Frozen input checksum differs for {subject}")
    reconstructions = {"frozen": frozen}
    training = {}
    for method in ("adapted", "scratch"):
        run_id = training_run_id(method, subject, steps, seed)
        fit = log_meta(run_id)
        check_meta(fit, cfg)
        ckpt = project_path(fit["checkpoint_best"])
        expected_init = src_hash if method == "adapted" else None
        if (sha256_file(ckpt) != fit["checkpoint_best_sha256"]
                or fit["init_checkpoint_sha256"] != expected_init
                or fit["g_sha256"] != acq["g_sha256"]):
            raise ValueError(f"Checkpoint or input lineage differs for {run_id}")
        if method == "adapted" and fit["init_weights_sha256"] != frozen["weights_sha256_before"]:
            raise ValueError(f"Adapted and Frozen started from different weights for {subject}")
        inference_log = STUDY_ROOT / "logs" / run_id / "inference.json"
        rec_meta = read_json(inference_log) if inference_log.exists() else None
        if rec_meta and project_path(rec_meta["reconstruction"]).exists():
            check_meta(rec_meta, cfg)
        else:
            rec_meta = measured_inference(run_id=run_id, method=method,
                                          subject=subject, checkpoint=ckpt,
                                          device=device, cfg=cfg)
        if (rec_meta["checkpoint_best_sha256"] != fit["checkpoint_best_sha256"]
                or rec_meta["g_sha256"] != acq["g_sha256"]):
            raise ValueError(f"Cached inference lineage differs for {run_id}")
        reconstructions[method] = rec_meta
        training[method] = fit

    hr_path = hr_path_for(subject)
    if sha256_file(hr_path) != acq["source_sha256"]:
        raise ValueError(f"Reference differs from the acquisition source for {subject}")
    hr = load_mri(hr_path, canonical=True)
    ref = hr.data
    spacing = tuple(float(x) for x in hr.voxel_spacing)
    mask = brain_mask(ref)
    rows = []
    for method in METHODS:
        meta = reconstructions.get(method, {})
        fit = training.get(method, {})
        path = project_path(meta["reconstruction"]) if meta else g_path
        if meta and sha256_file(path) != meta["reconstruction_sha256"]:
            raise ValueError(f"Reconstruction checksum differs for {method}/{subject}")
        sr = load_mri(path, canonical=True)
        if sr.data.shape != ref.shape or not np.allclose(sr.affine, hr.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Reference and {method} grids differ for {subject}")
        source_cost = source["train_seconds"] if method in ("adapted", "frozen") else 0.0
        target_cost = fit.get("train_seconds", 0.0)
        sinc_cost = acq["sinc_seconds"]
        model_cost = meta.get("inference_seconds", 0.0)
        t_mem = fit.get("peak_gpu_mb", 0.0)
        i_mem = meta.get("peak_gpu_mb", 0.0)
        rows.append({
            "subject_id": subject, "method": method, "scale": cfg["data"]["r"],
            "degradation": cfg["data"]["degradation"],
            "source_subject_id": source["subject"] if source_cost else "",
            "seed": base_seed if method == "frozen" else fit.get("seed", ""),
            "initialization": {"sinc": "none", "frozen": "theta_A frozen",
                               "adapted": "theta_A then target training",
                               "scratch": "independent random"}[method],
            "target_training_steps": fit.get("max_steps", 0),
            "checkpoint_step": meta.get("checkpoint_step", ""),
            **evaluate_reconstruction(ref, sr.data, mask, spacing, cfg),
            "source_training_time": source_cost, "target_training_time": target_cost,
            "sinc_time": sinc_cost, "model_inference_time": model_cost,
            "inference_time": sinc_cost + model_cost,
            "total_time_with_source": source_cost + target_cost + sinc_cost + model_cost,
            "peak_gpu_memory": max(t_mem, i_mem), "source_peak_gpu_memory": source["peak_gpu_mb"] if source_cost else 0,
            "training_peak_gpu_memory": t_mem, "inference_peak_gpu_memory": i_mem,
            "parameter_count": meta.get("n_params", 0),
            "checkpoint_path": meta.get("checkpoint_best", ""),
            "checkpoint_sha256": meta.get("checkpoint_best_sha256", ""),
            "reconstruction_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "config_id": config_id(cfg), "run_id": meta.get("run_id", f"sinc_{subject}"),
        })
    return rows


def summarize(rows):
    for method in METHODS:
        sub = [row for row in rows if row["method"] == method]
        for metric in (*METRICS, "source_training_time", "target_training_time",
                       "inference_time", "peak_gpu_memory", "parameter_count"):
            values = np.array([row[metric] for row in sub])
            yield {
                "method": method, "metric": metric, "n": len(values),
                "mean": np.mean(values), "std": np.std(values, ddof=1) if len(values) > 1 else "",
                "median": np.median(values),
            }


def paired(rows):
    by_subject = {}
    for row in rows:
        by_subject.setdefault(row["subject_id"], {})[row["method"]] = row
    comparison_rows = []
    pair_values = []
    for a, b in CONTRASTS:
        comparison = f"{LABELS[a]} - {LABELS[b]}"
        subjects = sorted(by_subject)
        for metric in METRICS:
            diffs = np.array([by_subject[s][a][metric] - by_subject[s][b][metric] for s in subjects])
            higher = metric in HIGHER_IS_BETTER
            benefit = diffs if higher else -diffs
            n = len(diffs)
            std = np.std(diffs, ddof=1) if n > 1 else np.nan
            p = stats.wilcoxon(diffs).pvalue if n >= 5 and np.any(diffs) else ""
            comparison_rows.append({
                "comparison": comparison, "metric": metric, "n": n,
                "mean_diff": np.mean(diffs), "std_diff": std if n > 1 else "",
                "median_diff": np.median(diffs), "min_diff": np.min(diffs), "max_diff": np.max(diffs),
                "wins": int(np.sum(benefit > 0)), "ties": int(np.sum(benefit == 0)),
                "losses": int(np.sum(benefit < 0)), "wilcoxon_p": p,
                "cohen_dz": np.mean(diffs) / std if std > 0 else "",
                "direction": "higher_is_better" if higher else "lower_is_better",
                "subjects": ";".join(subjects),
            })
            pair_values.extend({"subject_id": subject, "comparison": comparison,
                                "metric": metric, "difference": diff,
                                "improvement": gain}
                               for subject, diff, gain in zip(subjects, diffs, benefit))
    return comparison_rows, pair_values


def run_evaluation(split, subjects=None):
    cfg = load_config()
    if split == "test":
        require_frozen(cfg)
    all_subjects = split_lists(cfg)[split]
    subjects = subjects or all_subjects
    if not set(subjects) <= set(all_subjects) or len(set(subjects)) != len(subjects):
        raise ValueError(f"Invalid subject selection for {split}")
    steps = cfg["training"]["target_steps"]
    source = log_meta(training_run_id("source", split_lists(cfg)["source"][0],
                                     cfg["training"]["source_steps"], cfg["training"]["seed"]))
    check_meta(source, cfg)
    src_path = source_checkpoint(cfg, cfg["training"]["source_steps"], cfg["training"]["seed"])
    if sha256_file(src_path) != source["checkpoint_best_sha256"]:
        raise ValueError("Shared source checkpoint checksum differs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for subject in subjects:
        print(f"Evaluating {subject}", flush=True)
        try:
            rows.extend(evaluate_subject(subject, cfg, device, steps, source))
        except Exception as exc:
            record_failure(f"eval_{split}_{subject}", "evaluation", subject, exc)
            if rows:
                write_csv(table_path("per_subject", split, partial=True), rows)
            raise
    partial = subjects != all_subjects
    write_csv(table_path("per_subject", split, partial=partial), rows)
    write_csv(table_path("summary", split, partial=partial), list(summarize(rows)))
    comparisons, values = paired(rows)
    write_csv(table_path("paired_comparison", split, partial=partial), comparisons)
    write_csv(table_path("paired_differences", split, partial=partial), values)
    if not partial:
        table_path("per_subject", split, partial=True).unlink(missing_ok=True)
    for comparison in comparisons:
        if comparison["metric"] == "psnr":
            print(f"{comparison['comparison']}: {comparison['mean_diff']:+.3f} dB, "
                  f"{comparison['wins']}/{comparison['n']} improved")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("development", "test"))
    parser.add_argument("--subjects", nargs="+")
    args = parser.parse_args()
    run_evaluation(args.split, args.subjects)


if __name__ == "__main__":
    main()
