"""Run one frozen Stage 4 cohort with durable, content-addressed fit and evaluation caches."""

import argparse
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.signal.windows import tukey

from empirical_study.scripts import prepare_stage2 as p2
from empirical_study.scripts import prepare_stage3 as p3
from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts import run_stage3 as s3
from empirical_study.scripts.analyze_frequency import band_measures, checked_volume, residual_terms, spectrum
from empirical_study.scripts.eval_rq1 import evaluate_reconstruction, write_csv
from empirical_study.scripts.frequency_losses import LOSSES
from empirical_study.scripts.prepare_stage4 import LOCAL, MANIFEST, SPLIT
from empirical_study.scripts.stage2_common import LOGS, gpu, read_csv
from empirical_study.scripts.stage4_plan import FIT_METHODS, MATRIX, contract, plan, sha
from src.dataset import load_mri
from src.metrics import brain_mask
from src.self_supervised_dataset import _foreground_scale


def scoped(cfg, subject, source, *, source_fit=False, smoke=False):
    split = cfg["_split"]
    return {**cfg, "_split": {**split, "source": [{"id": source}],
                              "test": [] if source_fit or smoke else [subject],
                              "development": [subject] if smoke else [],
                              "held_out_unused": []}}


def checked_checkpoint(meta):
    path = rq.project_path(meta["checkpoint_best"])
    if rq.sha256_file(path) != meta["checkpoint_best_sha256"]:
        raise ValueError("Checkpoint content differs from its metadata")
    return path


def acquisition(subject, cells, physical):
    data = {}
    if "r2" in cells or "r4" in cells:
        data["r2"] = rq.prepare_lr(subject)
    if "r4" in cells:
        data["r4"] = p2.prepare_subject(subject)
    data.update(p3.prepare_subject(subject, [cell for cell in cells if cell in physical["conditions"]], physical)
                if set(cells).intersection(physical["conditions"]) else {})
    return data


def one(row, subject, cfg, observed, source, device, lock_hash, *, smoke=False):
    cell, method = row["cell"], row["method"]
    seed, steps = int(row["seed"]), int(row["steps"])
    source_ck = checked_checkpoint(source) if source else None
    source_hash = source["checkpoint_best_sha256"] if source else ""
    path = rq.project_path(observed["g_path"])
    identity = {
        "job": row["matrix_id"], "config": rq.config_id(cfg), "protocol": lock_hash,
        "seed": seed, "steps": steps, "input": rq.sha256_file(path),
        "coarse": observed.get("lr_sha256", ""), "source": source_hash,
        "weight": float(row["auxiliary_weight"]),
    }
    if identity["input"] != observed["g_sha256"]:
        raise ValueError("Prepared training observation has changed")
    key = f"s4_{row['cohort']}_{row['subject_id']}_{cell}_{method}_{sha(identity)[:20]}"
    row.update(run_id=key, source_checkpoint_sha256=source_hash)
    origin_path = LOGS / key / "stage4_origin.json"
    if origin_path.exists() and rq.read_json(origin_path) != identity:
        raise ValueError(f"Origin mismatch for {key}")
    rq.write_json(origin_path, identity)
    if method == "sinc":
        return {}, {}, {}

    fit, infer = {}, {}
    role = "adapted" if method in ("adapted", *LOSSES) else "source" if method == "source" else "scratch"
    if method in FIT_METHODS:
        saved = LOGS / key / "meta.json"
        if saved.exists():
            fit = rq.read_json(saved)
            fields = ("status", "config_id", "seed", "max_steps", "g_sha256", "init_checkpoint_sha256")
            expected = ("completed", identity["config"], seed, steps, identity["input"], source_hash or None)
            if tuple(fit[k] for k in fields) != expected:
                raise ValueError(f"Training metadata mismatch for {key}")
        else:
            pseudo = None
            if method in ("matched", "wdsr"):
                grid = s3.matched_grid(path, observed)

                def pseudo(image):
                    return grid.interpolate(grid.acquire(image))

            print(f"[fit] {key}", flush=True)
            torch.cuda.synchronize(device)
            fit = rq.train_self_supervised(
                run_id=key, subject=subject, init_checkpoint=source_ck, max_steps=steps,
                seed=seed, device=device, cfg=cfg, role=role, auxiliary_loss=LOSSES.get(method),
                auxiliary_weight=float(row["auxiliary_weight"]), resumable=True,
                input_path=path, degrade_slice=pseudo,
            )
            torch.cuda.synchronize(device)
            print(f"[fit complete] {key} ({fit['train_seconds']} s)", flush=True)
        checkpoint = checked_checkpoint(fit)
    else:
        checkpoint = source_ck
    if method != "source":
        saved = LOGS / key / ("meta.json" if method == "frozen" else "inference.json")
        if saved.exists():
            infer = rq.read_json(saved)
            if (infer["checkpoint_best_sha256"] != rq.sha256_file(checkpoint)
                    or infer["g_sha256"] != identity["input"] or infer["config_id"] != identity["config"]
                    or not infer["weights_unchanged"]
                    or rq.sha256_file(rq.project_path(infer["reconstruction"])) != infer["reconstruction_sha256"]):
                raise ValueError(f"Inference metadata mismatch for {key}")
        else:
            infer = rq.measured_inference(
                run_id=key, method=method, subject=subject, checkpoint=checkpoint,
                device=device, cfg=cfg, checkpoint_role=role, input_path=path,
            )
    complexity = s3.model_complexity(cfg)
    return {"run_id": key, "seed": seed, "parameter_count": complexity[0],
            "conv_macs_per_pixel": complexity[1]}, fit, infer


def evaluate_paper(subject, cell, observed, r2, trained, configurations):
    hr_path = rq.hr_path_for(subject)
    if rq.sha256_file(hr_path) != observed["source_sha256"]:
        raise ValueError("Reference checksum differs from simulation")
    hr = load_mri(hr_path, canonical=True)
    mask = brain_mask(hr.data)
    sinc = checked_volume(observed["g_path"], observed["g_sha256"], hr)
    r2_sinc = sinc if cell == "r2" else checked_volume(r2["g_path"], r2["g_sha256"], hr)
    normalizer = _foreground_scale(r2_sinc)
    n = hr.data.shape[0]
    spacing = hr.voxel_spacing[0]
    cutoff = 1 / (2 * int(cell[-1]) * spacing)
    freq = np.fft.rfftfreq(n, d=spacing)
    window = tukey(n, alpha=0.25).astype(np.float32)
    reference = spectrum(hr.data, window, normalizer)
    rows = {}
    for method, (origin, fit, info) in trained.items():
        rec_path = info.get("reconstruction", observed["g_path"])
        rec_hash = info.get("reconstruction_sha256", observed["g_sha256"])
        volume = sinc if method == "sinc" else checked_volume(rec_path, rec_hash, hr)
        transformed = spectrum(volume, window, normalizer)
        rows[method] = {
            **evaluate_reconstruction(hr.data, volume, mask, hr.voxel_spacing, configurations[method]),
            **band_measures(reference, transformed, freq, cutoff, n),
            **residual_terms(hr.data, sinc, volume, mask),
            "parameter_count": origin.get("parameter_count", 0),
            "conv_macs_per_pixel": origin.get("conv_macs_per_pixel", 0),
            "target_training_time": fit.get("train_seconds", 0),
            "training_peak_gpu_memory": fit.get("peak_gpu_mb", 0),
            "inference_peak_gpu_memory": info.get("peak_gpu_mb", 0),
            "model_inference_time": info.get("inference_seconds", 0),
            "sinc_time": observed["sinc_seconds"],
            "inference_time": observed["sinc_seconds"] + info.get("inference_seconds", 0),
            "input_sha256": observed["g_sha256"], "observation_sha256": observed.get("lr_sha256", ""),
            "checkpoint_sha256": info.get("checkpoint_best_sha256", ""),
            "checkpoint_path": info.get("checkpoint_best", ""),
            "reconstruction_sha256": rec_hash, "reconstruction_path": rec_path,
            "config_id": rq.config_id(configurations[method]), "status": "completed",
        }
    return rows


def result_path(row):
    return LOCAL / "evaluations" / f"{row['matrix_id'].replace('/', '_')}.json"


def fail(row, exc, cells, persist):
    row.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
    print(f"[failed] {row['matrix_id']} {row['failure']}", flush=True)
    rq.write_json(LOCAL / "failures" / f"{row['matrix_id'].replace('/', '_')}.json",
                  {"matrix_id": row["matrix_id"], "failure": row["failure"], "traceback": traceback.format_exc()})
    persist(cells)


def run_group(jobs, plans, cfgs, sources, physical, device, local, lock_hash, *, smoke=False):
    alias = jobs[0]["subject_id"]
    name = local["subjects"][alias]

    def persist(rows):
        if not smoke:
            write_csv(MATRIX, rows)

    manifest = {r["subject_id"]: r for r in read_csv(MANIFEST)}
    if rq.sha256_file(rq.hr_path_for(name)) != manifest[alias]["sha256"]:
        raise ValueError(f"Frozen raw input checksum mismatch: {alias}")
    cells = sorted({r["cell"] for r in jobs})
    observed = acquisition(name, cells, physical)
    for cell in cells:
        pending = [r for r in jobs if r["cell"] == cell]
        has_source = pending[0]["method"] == "source"
        by_alias = {}
        for row in pending:
            source = sources.get((cell, row["source"]))
            original_source = (local["subjects"][row["source"]] if row["source"]
                               else local["subjects"]["A"])
            configuration = scoped(cfgs.get((cell, row["method"]), cfgs["r2", "adapted"]),
                                   name, original_source, source_fit=has_source, smoke=smoke)
            if smoke:
                configuration = {**configuration, "training": {**configuration["training"], "val_every": 10}}
            try:
                values = one(row, name, configuration, observed[cell], source, device, lock_hash, smoke=smoke)
                if has_source:
                    sources[cell, row["source"]] = values[1]
                    row.update(status="completed", failure="")
                else:
                    by_alias.setdefault(row["source"] if row["cohort"] == "supplement" else "main", []).append(
                        (row, configuration, values))
            except Exception as exc:
                fail(row, exc, plans, persist)
        for subgroup in by_alias.values():
            values = {row["method"]: value for row, _, value in subgroup}
            configs = {row["method"]: cfg for row, cfg, _ in subgroup}
            try:
                cache_key = sha({
                    "protocol": lock_hash, "ref": observed[cell]["source_sha256"],
                    "reconstructions": {m: v[2].get("reconstruction_sha256", observed[cell]["g_sha256"])
                                        for m, v in values.items()},
                    "runs": [row["run_id"] for row, _, _ in subgroup],
                })
                if all(result_path(row).exists() and rq.read_json(result_path(row))["cache"] == cache_key
                       for row, _, _ in subgroup):
                    metrics = {row["method"]: rq.read_json(result_path(row))["metrics"] for row, _, _ in subgroup}
                elif cell in physical["conditions"]:
                    trained = {method: value for method, value in values.items() if method != "sinc"}
                    if "legacy" in trained and "matched" in trained and (
                        trained["legacy"][1]["init_weights_sha256"] != trained["matched"][1]["init_weights_sha256"]
                    ):
                        raise ValueError("Physical EDSR comparisons must share initial weights")
                    measured, _ = s3.evaluate(
                        name, cell, list(values), trained, rq.project_path(observed[cell]["g_path"]),
                        observed[cell], configs, f"stage4_{jobs[0]['cohort']}", physical,
                    )
                    metrics = {r["method"]: r for r in measured}
                else:
                    if "frozen" in values:
                        digest = values["frozen"][2]["weights_sha256_before"]
                        if any(values[method][1]["init_weights_sha256"] != digest
                               for method in ("adapted", *LOSSES) if method in values):
                            raise ValueError("Frozen, Adapted and auxiliary losses must share initialization")
                    metrics = evaluate_paper(name, cell, observed[cell], observed["r2"], values, configs)
                for row, _, _ in subgroup:
                    rq.write_json(result_path(row), {"cache": cache_key, "metrics": metrics[row["method"]]})
                    row.update(status="completed", failure="")
                print(f"[evaluated] {jobs[0]['cohort']}/{alias}/{cell} {','.join(values)}", flush=True)
            except Exception as exc:
                for row, _, _ in subgroup:
                    fail(row, exc, plans, persist)
        persist(plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("plan", "pilot", "validation", "supplement"))
    parser.add_argument("--subjects", nargs="+", help="Select a batch by stage-local identifier")
    args = parser.parse_args()
    lock, rows = plan()
    if args.phase == "plan":
        return
    local = rq.read_json(SPLIT)
    cfgs, history_sources, _, physical = contract()
    sources = {(cell, "A"): source for cell, source in history_sources.items()}
    device = gpu()
    lock_hash = sha(lock)
    smoke_path = LOCAL / "smoke.json"
    if args.phase == "pilot":
        jobs = [{**row, "subject_id": "D01", "cohort": "pilot", "steps": 12 if row["steps"] else 0,
                 "seed": rq.per_subject_seed(42, local["subjects"]["D01"]),
                 "matrix_id": "pilot/" + row["matrix_id"].split("/", 2)[-1]}
                for row in rows if row["cohort"] == "new" and row["subject_id"] == local["new"][0]]
        run_group(jobs, rows, cfgs, sources, physical, device, local, lock_hash, smoke=True)
        rq.write_json(smoke_path, {"lock": lock_hash, "jobs": jobs,
                                  "success": all(row["status"] == "completed" for row in jobs)})
        if any(row["status"] != "completed" for row in jobs):
            raise RuntimeError("Development smoke failed")
        return
    smoke = rq.read_json(smoke_path)
    if not smoke["success"] or smoke["lock"] != lock_hash:
        raise ValueError("A complete development smoke is required for this frozen plan")
    cohort = "new" if args.phase == "validation" else "supplement"
    if cohort == "supplement" and any(row["status"] == "planned" for row in rows if row["cohort"] == "new"):
        raise ValueError("Attempt the complete Task B matrix before the source supplement")
    source_jobs = [row for row in rows if row["cohort"] == cohort and row["method"] == "source"]
    for row in source_jobs:
        run_group([row], rows, cfgs, sources, physical, device, local, lock_hash)
    planned = local["new"] if cohort == "new" else local["source_targets"]
    selected = args.subjects or planned
    if len(selected) != len(set(selected)) or not set(selected) <= set(planned):
        raise ValueError("Batch includes duplicate or out-of-cohort aliases")
    for alias in selected:
        jobs = [r for r in rows if r["cohort"] == cohort and r["subject_id"] == alias and not r["reused_from"]]
        try:
            run_group(jobs, rows, cfgs, sources, physical, device, local, lock_hash)
        except Exception as exc:
            for row in jobs:
                if row["status"] != "completed":
                    fail(row, exc, rows, lambda value: write_csv(MATRIX, value))
    if any(r["status"] == "failed" for r in rows if r["cohort"] == cohort):
        raise RuntimeError("Some planned runs failed. Inspect the matrix and re-run the phase to retry.")


if __name__ == "__main__":
    main()
