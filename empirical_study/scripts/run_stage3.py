"""Pilot, freeze, fit, and evaluate Stage 3 without touching prior results."""

import argparse
from datetime import datetime, timezone

import numpy as np
from scipy.signal.windows import tukey
import torch

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_frequency import band_measures, residual_terms, spectrum
from empirical_study.scripts.eval_rq1 import evaluate_reconstruction, write_csv
from empirical_study.scripts.prepare_stage3 import MANIFEST, acq_config, lr_path, spec
from empirical_study.scripts.stage2_common import LOGS, RESULTS, git_commit, gpu, read_csv
from src.acquisition import SliceGrid, sampled_fwhm_mm
from src.dataset import load_mri
from src.edsr import count_parameters
from src.metrics import brain_mask
from src.self_supervised_dataset import _foreground_scale

METHODS = ("sinc", "legacy", "matched", "wdsr")
LABELS = {"sinc": "Sinc", "legacy": "EDSR-Legacy", "matched": "EDSR-Matched", "wdsr": "WDSR-Matched"}
LOCK = rq.STUDY_ROOT / "configs" / "stage3_frozen.json"


def config_for(base, contract, condition, method):
    cfg = {**base, "data": {**base["data"], "r": float(contract["spacing_factor"]),
                            "condition": condition, "acquisition": acq_config(contract, condition),
                            "pseudopair": "legacy_rect_fermi" if method == "legacy" else "matched_gaussian"},
           "model": contract["networks"]["wdsr"] if method == "wdsr" else base["model"]}
    cfg["_stage3"] = {"method": method, "spectral": contract["spectral"]}
    return cfg


def acquisition_for(manifest, subject, condition, contract):
    meta = manifest[subject][condition]
    path = lr_path(subject, condition)
    if (meta["acquisition"] != acq_config(contract, condition)
            or rq.sha256_file(path) != meta["g_sha256"]
            or rq.sha256_file(rq.project_path(meta["lr_path"])) != meta["lr_sha256"]):
        raise ValueError(f"Acquisition lineage mismatch for {condition}/{subject}")
    return path, meta


def matched_grid(path, acquisition):
    # Use the prepared LR-derived volume for geometry, never the HR image.
    observed = load_mri(path, canonical=True)
    return SliceGrid(observed.data.shape[1], observed.voxel_spacing[1],
                     acquisition["thickness_mm"], acquisition["lr_spacing_mm"][0])


def model_complexity(cfg):
    model = rq.build_model(cfg, torch.device("cpu"))
    macs = sum(m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
               for m in model.modules() if isinstance(m, torch.nn.Conv2d))
    return count_parameters(model), macs


def fit_and_infer(subject, condition, method, cfg, path, acq, device):
    config = rq.config_id(cfg)
    run = f"s3_{condition}_{method}_{subject}_{config[-12:]}"
    origin_path = LOGS / run / "stage3_origin.json"
    fit_path = LOGS / run / "meta.json"
    inference_path = LOGS / run / "inference.json"
    seed = rq.per_subject_seed(cfg["training"]["seed"], subject)
    parameters, macs = model_complexity(cfg)
    steps = cfg["training"]["target_steps"]
    expected = {"run_id": run, "subject_id": subject, "condition": condition, "method": method,
                "config_id": config, "g_sha256": acq["g_sha256"], "lr_sha256": acq["lr_sha256"],
                "seed": seed, "steps": steps}
    if not origin_path.exists():
        if len(list(LOGS.glob("s3_*/stage3_origin.json"))) >= spec()["max_gpu_fits"]:
            raise RuntimeError("The frozen Stage 3 GPU-fit budget is exhausted")
        rq.write_json(origin_path, {**expected, "code_commit": git_commit(),
                                    "parameter_count": parameters, "conv_macs_per_pixel": macs})
    origin = rq.read_json(origin_path)
    if any(origin[key] != val for key, val in expected.items()):
        raise ValueError(f"Run inputs differ from origin for {run}")
    if fit_path.exists():
        fit = rq.read_json(fit_path)
        if (fit["status"], fit["g_sha256"], fit["config_id"], fit["seed"], fit["max_steps"]) != (
                "completed", acq["g_sha256"], config, seed, steps):
            raise ValueError(f"Invalid completed fit for {run}")
        print(f"[reuse fit] {run}", flush=True)
    else:
        pseudo = None
        if method != "legacy":
            grid = matched_grid(path, acq)

            def pseudo(image):
                return grid.interpolate(grid.acquire(image))

            rq.write_json(LOGS / run / "pseudopair_geometry.json", {
                "axis": "A", "input_pitch_mm": grid.pitch_mm, "thickness_mm": grid.thickness_mm,
                "sampled_fwhm_mm": sampled_fwhm_mm(grid.profile, grid.pitch_mm),
                "slice_spacing_mm": grid.spacing_mm, "sample_centers_native_voxels": grid.positions.tolist(),
            })
        print(f"[fit] {run}", flush=True)
        try:
            fit = rq.train_self_supervised(
                run_id=run, subject=subject, role="scratch", init_checkpoint=None, max_steps=steps,
                seed=seed, device=device, cfg=cfg, resumable=True, input_path=path, degrade_slice=pseudo,
            )
        except (Exception, KeyboardInterrupt) as exc:
            rq.record_failure(run, method, subject, exc)
            raise
        print(f"[done] {run} · {fit['train_seconds']:.2f}s · {fit['peak_gpu_mb']:.1f} MiB", flush=True)
    ck = rq.project_path(fit["checkpoint_best"])
    if rq.sha256_file(ck) != fit["checkpoint_best_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {run}")
    if inference_path.exists():
        inference = rq.read_json(inference_path)
        if (inference["checkpoint_best_sha256"] != fit["checkpoint_best_sha256"]
                or inference["config_id"] != config or inference["g_sha256"] != acq["g_sha256"]
                or rq.sha256_file(rq.project_path(inference["reconstruction"])) != inference["reconstruction_sha256"]):
            raise ValueError(f"Inference cache mismatch: {run}")
    else:
        try:
            inference = rq.measured_inference(
                run_id=run, method=method, subject=subject, checkpoint=ck, device=device,
                cfg=cfg, checkpoint_role="scratch", input_path=path,
            )
        except (Exception, KeyboardInterrupt) as exc:
            rq.record_failure(run, method, subject, exc)
            raise
    return origin, fit, inference


def evaluate(subject, condition, methods, trained, path, acq, cfg, group, contract):
    # The identical observed image is used for every method and as the normalization anchor.
    recon = {"sinc": acq["g_sha256"]}
    recon.update({method: value[2]["reconstruction_sha256"] for method, value in trained.items()})
    fingerprint = {"observation": acq["lr_sha256"], "input": acq["g_sha256"],
                   "ref": acq["source_sha256"], "reconstructions": recon,
                   "configs": {m: rq.config_id(cfg[m]) for m in methods},
                   "checkpoints": {m: info[1]["checkpoint_best_sha256"] for m, info in trained.items()}}
    tag = "-".join(methods)
    cache = LOGS / "stage3_evaluations" / f"{group}_{condition}_{subject}_{tag}.json"
    if cache.exists():
        saved = rq.read_json(cache)
        if saved["fingerprint"] != fingerprint:
            raise ValueError(f"Evaluation inputs changed for {condition}/{subject}")
        return saved["rows"], saved["spectra"]
    reference_path = rq.hr_path_for(subject)
    if rq.sha256_file(reference_path) != acq["source_sha256"]:
        raise ValueError(f"Reference hash mismatch for {subject}")
    hr = load_mri(reference_path, canonical=True)
    coarse = load_mri(rq.project_path(acq["lr_path"]), canonical=True)
    sinc = load_mri(path, canonical=True)
    if (list(coarse.data.shape) != acq["lr_shape"]
            or not np.allclose(coarse.affine, acq["coarse_affine"], atol=1e-5, rtol=0)
            or sinc.data.shape != hr.data.shape
            or not np.allclose(sinc.affine, hr.affine, atol=1e-5, rtol=0)):
        raise ValueError(f"Observed/reconstruction affine mismatch for {condition}/{subject}")
    mask = brain_mask(hr.data)
    n = hr.data.shape[0]
    frequencies = np.fft.rfftfreq(n, d=hr.voxel_spacing[0])
    cutoff = acq["observation_nyquist_cycles_mm"]
    window = tukey(n, alpha=contract["spectral"]["tukey_alpha"]).astype(np.float32)
    normalizer = _foreground_scale(sinc.data)
    reference = spectrum(hr.data, window, normalizer)
    spectra, rows = [], []
    for method in ("hr", *methods):
        origin, stats, info = trained.get(method, ({}, {}, {}))
        if method == "hr":
            image = hr.data
        elif method == "sinc":
            image = sinc.data
        else:
            v = load_mri(rq.project_path(info["reconstruction"]), canonical=True)
            if v.data.shape != hr.data.shape or not np.allclose(v.affine, hr.affine, atol=1e-5, rtol=0):
                raise ValueError(f"Native output grid differs for {condition}/{subject}/{method}")
            image = v.data
        fft = reference if method == "hr" else spectrum(image, window, normalizer)
        amplitude = np.sqrt(np.mean(abs(fft) ** 2, axis=1, dtype=np.float64))
        spectra.extend({"subject_id": subject, "condition": condition, "method": method,
                        "nyquist_cycles_mm": cutoff, "frequency_cycles_mm": f, "rms_amplitude": a}
                       for f, a in zip(frequencies, amplitude))
        if method == "hr":
            continue
        train_gpu, infer_gpu = stats.get("peak_gpu_mb", 0.0), info.get("peak_gpu_mb", 0.0)
        rows.append({
            "subject_id": subject, "condition": condition, "split": group, "method": method,
            "scale": contract["spacing_factor"], "thickness_mm": acq["thickness_mm"],
            "slice_spacing_mm": acq["lr_spacing_mm"][0], "gap_mm": acq["gap_mm"],
            "nyquist_cycles_mm": cutoff, "seed": origin.get("seed", ""),
            "target_training_steps": stats.get("max_steps", 0), "best_step": stats.get("best_step", ""),
            "best_val_l1": stats.get("best_val_l1", ""),
            **evaluate_reconstruction(hr.data, image, mask, hr.voxel_spacing, cfg[method]),
            **band_measures(reference, fft, frequencies, cutoff, n),
            **residual_terms(hr.data, sinc.data, image, mask),
            "parameter_count": origin.get("parameter_count", 0),
            "conv_macs_per_pixel": origin.get("conv_macs_per_pixel", 0),
            "target_training_time": stats.get("train_seconds", 0.0),
            "model_inference_time": info.get("inference_seconds", 0.0), "sinc_time": acq["sinc_seconds"],
            "inference_time": acq["sinc_seconds"] + info.get("inference_seconds", 0.0),
            "training_peak_gpu_memory": train_gpu, "inference_peak_gpu_memory": infer_gpu,
            "peak_gpu_memory": max(train_gpu, infer_gpu),
            "run_id": info.get("run_id", f"s3_{condition}_sinc_{subject}"),
            "config_id": rq.config_id(cfg[method]), "code_commit": origin.get("code_commit", git_commit()),
            "observation_sha256": acq["lr_sha256"], "input_sha256": acq["g_sha256"],
            "init_weights_sha256": stats.get("init_weights_sha256", ""),
            "checkpoint_sha256": info.get("checkpoint_best_sha256", ""),
            "checkpoint_path": info.get("checkpoint_best", ""),
            "reconstruction_sha256": recon[method],
            "reconstruction_path": info.get("reconstruction", acq["g_path"]), "status": "completed",
        })
    rq.write_json(cache, {"fingerprint": fingerprint, "rows": rows, "spectra": spectra})
    return rows, spectra


def code_fingerprint():
    files = (
        "src/acquisition.py", "src/wdsr.py", "src/edsr.py", "src/self_supervised_dataset.py",
        "src/degradation.py", "src/metrics.py", "src/dataset.py",
        "empirical_study/scripts/rq1_common.py", "empirical_study/scripts/run_stage3.py",
        "empirical_study/scripts/prepare_stage3.py", "empirical_study/scripts/analyze_frequency.py",
        "empirical_study/scripts/eval_rq1.py",
    )
    return {name: rq.sha256_file(rq.PROJECT_ROOT / name) for name in files}


def run(phase):
    base = rq.load_config()
    rq.require_frozen(base)
    contract = spec()
    roles = rq.split_lists(base)
    dev, test = contract["pilot_subjects"], roles["test"]
    if not dev or not set(dev) <= set(roles["development"]) or len(test) != 8:
        raise ValueError("Unexpected development/test assignment")
    if (len(dev) + len(test)) * len(contract["conditions"]) * 3 > contract["max_gpu_fits"]:
        raise ValueError("Configured GPU-fit budget is insufficient")
    manifest = rq.read_json(MANIFEST)["subjects"]
    for subject in (*dev, *test):
        no_gap, with_gap = (manifest[subject][c] for c in contract["conditions"])
        if (no_gap["lr_spacing_mm"] != with_gap["lr_spacing_mm"]
                or no_gap["coarse_affine"] != with_gap["coarse_affine"]
                or no_gap["source_sha256"] != with_gap["source_sha256"]):
            raise ValueError(f"Gap conditions must share the observation grid: {subject}")
    configs = {condition: {m: config_for(base, contract, condition, m) for m in METHODS}
               for condition in contract["conditions"]}
    frozen = {
        "spec": contract, "development": dev, "test": test,
        "code_sha256": code_fingerprint(),
        "config_ids": {c: {m: rq.config_id(cfg) for m, cfg in v.items()} for c, v in configs.items()},
        "acquisition_manifest_sha256": rq.sha256_file(MANIFEST),
    }
    device = gpu()

    def cohort(split, subjects, methods):
        results, profiles = [], []
        for condition, configs_for_condition in configs.items():
            for subject in subjects:
                path, acq = acquisition_for(manifest, subject, condition, contract)
                trained = {m: fit_and_infer(subject, condition, m, configs_for_condition[m], path, acq, device)
                           for m in methods if m != "sinc"}
                if "legacy" in trained and "matched" in trained:
                    if trained["legacy"][1]["init_weights_sha256"] != trained["matched"][1]["init_weights_sha256"]:
                        raise ValueError("EDSR arms must start from the same weights")
                print(f"[evaluate {split}] {condition}/{subject} · {', '.join(methods)}", flush=True)
                try:
                    rows, spectra = evaluate(subject, condition, methods, trained, path, acq,
                                             configs_for_condition, split, contract)
                except (Exception, KeyboardInterrupt) as exc:
                    rq.record_failure(f"s3_eval_{split}_{condition}_{subject}", "evaluation", subject, exc)
                    raise
                results.extend(rows)
                profiles.extend(spectra)
        return results, profiles

    lock = rq.read_json(LOCK) if LOCK.exists() else {**frozen, "pilots": {}}
    if any(lock.get(key) != value for key, value in frozen.items()):
        raise ValueError("Stage 3 freeze does not match configuration, code or acquisition data")
    for question, methods in (("rq4", METHODS[:3]), ("rq5", ("wdsr",))):
        if question == "rq5" and phase == "rq4":
            break
        if question == "rq4" and phase == "rq5":
            if "rq4" not in lock["pilots"] or not (RESULTS / "RQ4_per_subject.csv").exists():
                raise ValueError("Complete and freeze RQ4 before RQ5")
            continue
        if question not in lock["pilots"]:
            pilot, _ = cohort("development", dev, methods)
            pilot_path = RESULTS / f"{question.upper()}_stage3_pilot.csv"
            write_csv(pilot_path, pilot)
            lock["pilots"][question] = {"sha256": rq.sha256_file(pilot_path),
                                         "frozen_utc": datetime.now(timezone.utc).isoformat()}
            rq.write_json(LOCK, lock)
            print(f"[frozen] {question.upper()}", flush=True)
        if phase != "pilot":
            rows, profiles = cohort("test", test, methods)
            if question == "rq5":
                reused = [r for r in read_csv(RESULTS / "RQ4_per_subject.csv")
                          if r["method"] in ("sinc", "matched")]
                if len(reused) != 2 * len(test) * len(contract["conditions"]):
                    raise ValueError("RQ5 requires every RQ4 Sinc and matched EDSR result")
                for row in reused:
                    if (rq.sha256_file(rq.project_path(row["reconstruction_path"])) != row["reconstruction_sha256"]
                            or (row["checkpoint_path"] and rq.sha256_file(rq.project_path(row["checkpoint_path"]))
                                != row["checkpoint_sha256"])):
                        raise ValueError(f"RQ4 reuse checksum differs for {row['run_id']}")
                by_subject = {(r["subject_id"], r["condition"]): r for r in reused if r["method"] == "matched"}
                for row in rows:
                    edsr = by_subject[row["subject_id"], row["condition"]]
                    if any(str(row[key]) != edsr[key] for key in
                           ("input_sha256", "observation_sha256", "seed", "target_training_steps")):
                        raise ValueError("Matched EDSR and WDSR must use identical observations and training budget")
                rows = reused + rows
                profiles = [r for r in read_csv(RESULTS / "RQ4_spectral_profiles.csv")
                            if r["method"] in ("hr", "sinc", "matched")] + [
                                r for r in profiles if r["method"] == "wdsr"]
            write_csv(RESULTS / f"{question.upper()}_per_subject.csv", rows)
            write_csv(RESULTS / f"{question.upper()}_spectral_profiles.csv", profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "pilot", "rq4", "rq5"), default="all")
    run(parser.parse_args().phase)


if __name__ == "__main__":
    main()
