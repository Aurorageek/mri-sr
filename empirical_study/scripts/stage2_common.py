"""Stage 2 orchestration built on the frozen RQ1 trainer and evaluator."""

import csv
import subprocess

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import METRICS, HIGHER_IS_BETTER, evaluate_reconstruction, write_csv
from empirical_study.scripts.frequency_losses import LOSSES
from empirical_study.scripts.prepare_stage2 import R4_MANIFEST
from empirical_study.scripts.train_rq1 import source_checkpoint
from src.dataset import load_mri
from src.metrics import brain_mask

RESULTS = rq.STUDY_ROOT / "results"
LOGS = rq.STUDY_ROOT / "logs"
CHECKPOINTS = RESULTS / "checkpoints"
LABELS = {"sinc": "Sinc", "frozen": "Frozen", "adapted": "Adapted", "scratch": "Scratch",
          "wavelet": "Wavelet", "fourier": "Fourier"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def stage_config(question):
    cfg = rq.load_config()
    rq.require_frozen(cfg)
    spec = yaml.safe_load((rq.STUDY_ROOT / f"configs/{question}.yaml").read_text(encoding="utf-8"))
    cfg["_stage2"] = spec
    if question == "rq2":
        cfg["data"].update(r=float(spec["scales"][0]), lr_suffix="_sinc_r4_paper.nii.gz",
                           acquisition=spec["acquisition"])
    return cfg, spec


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rq.PROJECT_ROOT, text=True).strip()


def prepared(subject, scale):
    path = rq.g_path_for(subject, scale)
    manifest = R4_MANIFEST if scale == 4 else RESULTS / "lr_manifest.json"
    meta = rq.read_json(manifest)["subjects"][subject]
    if rq.sha256_file(path) != meta["g_sha256"]:
        raise ValueError(f"Prepared r={scale} input hash mismatch for {subject}")
    return meta


def run_id(question, method, subject, cfg, *, weight=None):
    level = f"_w{weight:g}" if weight is not None else ""
    return f"{question}_r{int(cfg['data']['r'])}_{method}{level}_{subject}_{rq.config_id(cfg)[-12:]}"


def fit(question, method, subject, cfg, device, source=None, weight=None):
    job = run_id(question, method, subject, cfg, weight=weight)
    entry = LOGS / job / "meta.json"
    r = int(cfg["data"]["r"])
    metadata = prepared(subject, r)
    source_file = rq.project_path(source["checkpoint_best"]) if source else None
    source_hash = rq.sha256_file(source_file) if source_file else None
    if source and source_hash != source["checkpoint_best_sha256"]:
        raise ValueError("Source checkpoint hash mismatch")
    t = cfg["training"]
    steps = t["source_steps"] if method == "source" else t["target_steps"]
    seed = t["seed"] if method == "source" else rq.per_subject_seed(t["seed"], subject)
    role = "adapted" if method in LOSSES else method
    expected = {
        "run_id": job, "max_steps": steps, "seed": seed, "config_id": rq.config_id(cfg),
        "g_sha256": metadata["g_sha256"], "init_checkpoint_sha256": source_hash,
    }
    if entry.exists():
        saved = rq.read_json(entry)
        if all(saved.get(key) == val for key, val in expected.items()) and (
                rq.sha256_file(rq.project_path(saved["checkpoint_best"])) == saved["checkpoint_best_sha256"]):
            print(f"[reuse] {job}", flush=True)
            return saved
        raise ValueError(f"Completed fit does not match its inputs: {job}")
    origin = LOGS / job / "stage2_origin.json"
    if not origin.exists():
        rq.write_json(origin, {
            **expected, "subject": subject, "role": method, "scale": r, "auxiliary_weight": weight,
            "code_commit": git_commit(), "status": "running",
        })
    print(f"[train] {job}", flush=True)
    try:
        meta = rq.train_self_supervised(
            run_id=job, subject=subject, init_checkpoint=source_file, max_steps=steps, seed=seed,
            device=device, cfg=cfg, role=role, auxiliary_loss=LOSSES.get(method),
            auxiliary_weight=weight or 0.0, resumable=True,
        )
    except (Exception, KeyboardInterrupt) as exc:
        rq.record_failure(job, method, subject, exc)
        raise
    print(f"[done] {job} at {meta['best_step']}, L1 {meta['best_val_l1']:.6f}, "
          f"{meta['train_seconds']:.1f}s", flush=True)
    return meta


def rq1_source(cfg):
    base = rq.load_config()
    t = base["training"]
    path = source_checkpoint(base, t["source_steps"], t["seed"])
    saved = rq.read_json(LOGS / path.parent.name / "meta.json")
    source_id = rq.split_lists(cfg)["source"][0]
    if (saved["subject"] != source_id or saved["config_id"] != rq.config_id(base)
            or saved["g_sha256"] != prepared(source_id, 2)["g_sha256"]
            or saved["checkpoint_best_sha256"] != rq.sha256_file(path)
            or saved["max_steps"] != t["source_steps"]):
        raise ValueError("RQ1 source checkpoint lineage mismatch")
    return saved


def infer(question, method, subject, cfg, device, source, fit_meta=None):
    r = int(cfg["data"]["r"])
    job = fit_meta["run_id"] if fit_meta else run_id(question, method, subject, cfg)
    ck = source if method == "frozen" else fit_meta
    ck_path = rq.project_path(ck["checkpoint_best"])
    path = LOGS / job / ("meta.json" if method == "frozen" else "inference.json")
    g = prepared(subject, r)
    if path.exists():
        meta = rq.read_json(path)
        if (meta["config_id"] != rq.config_id(cfg) or meta["g_sha256"] != g["g_sha256"]
                or meta["checkpoint_best_sha256"] != ck["checkpoint_best_sha256"]
                or rq.sha256_file(rq.project_path(meta["reconstruction"])) != meta["reconstruction_sha256"]):
            raise ValueError(f"Cached inference inputs differ for {job}")
        return meta
    if rq.sha256_file(ck_path) != ck["checkpoint_best_sha256"]:
        raise ValueError(f"Inference checkpoint changed for {subject}/{method}")
    try:
        return rq.measured_inference(
            run_id=job, method=method, subject=subject, checkpoint=ck_path, device=device,
            cfg=cfg, checkpoint_role="adapted" if method in LOSSES else None,
        )
    except (Exception, KeyboardInterrupt) as exc:
        rq.record_failure(job, method, subject, exc)
        raise


def evaluate(question, subject, cfg, reconstructions, fits, source):
    r = int(cfg["data"]["r"])
    g = prepared(subject, r)
    hr_path = rq.hr_path_for(subject)
    if rq.sha256_file(hr_path) != g["source_sha256"]:
        raise ValueError(f"Reference hash mismatch for {subject}")
    hr = load_mri(hr_path, canonical=True)
    mask = brain_mask(hr.data)
    rows = []
    for method, info in reconstructions.items():
        fit_meta = fits.get(method, {})
        run = info["run_id"] if info else run_id(question, "sinc", subject, cfg)
        origin = LOGS / run / "stage2_origin.json"
        origin_meta = rq.read_json(origin) if origin.exists() else {}
        output = rq.project_path(info["reconstruction"] if info else g["g_path"])
        volume = load_mri(output, canonical=True)
        if volume.data.shape != hr.data.shape or not np.allclose(hr.affine, volume.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Reference grid mismatch: {subject}/{method}")
        shared_source = source if method not in ("sinc", "scratch") else {}
        if method == "frozen" and info["weights_sha256_before"] != info["weights_sha256_after"]:
            raise ValueError("Frozen weights changed")
        if method in ("adapted", *LOSSES) and (
                fit_meta["init_checkpoint_sha256"] != shared_source["checkpoint_best_sha256"]):
            raise ValueError(f"Unmatched source initialization for {run}")
        if method == "scratch" and fit_meta["init_checkpoint_sha256"] is not None:
            raise ValueError("Scratch inherited weights")
        target_memory, infer_memory = fit_meta.get("peak_gpu_mb", 0), info.get("peak_gpu_mb", 0)
        rows.append({
            "subject_id": subject, "method": method, "scale": r, "degradation": "paper",
            "source_subject_id": shared_source.get("subject", ""),
            "seed": fit_meta.get("seed", shared_source.get("seed", "")),
            "initialization": {"sinc": "none", "scratch": "independent random",
                               "frozen": "theta_A frozen"}.get(method, "theta_A then target training"),
            "target_training_steps": fit_meta.get("max_steps", 0),
            "checkpoint_step": info.get("checkpoint_step", ""),
            **evaluate_reconstruction(hr.data, volume.data, mask, hr.voxel_spacing, cfg),
            "source_training_time": shared_source.get("train_seconds", 0.0),
            "target_training_time": fit_meta.get("train_seconds", 0.0),
            "sinc_time": g["sinc_seconds"], "model_inference_time": info.get("inference_seconds", 0),
            "inference_time": g["sinc_seconds"] + info.get("inference_seconds", 0),
            "peak_gpu_memory": max(target_memory, infer_memory),
            "source_peak_gpu_memory": shared_source.get("peak_gpu_mb", 0.0),
            "training_peak_gpu_memory": target_memory, "inference_peak_gpu_memory": infer_memory,
            "parameter_count": info.get("n_params", 0), "config_id": rq.config_id(cfg),
            "run_id": run, "checkpoint_path": info.get("checkpoint_best", ""),
            "checkpoint_sha256": info.get("checkpoint_best_sha256", ""),
            "reconstruction_path": output.relative_to(rq.PROJECT_ROOT).as_posix(),
            "reconstruction_sha256": info.get("reconstruction_sha256", g["g_sha256"]),
            "input_sha256": g["g_sha256"], "source_checkpoint_sha256": shared_source.get("checkpoint_best_sha256", ""),
            "initial_weights_sha256": fit_meta.get("init_weights_sha256", info.get("weights_sha256_before", "")),
            "code_commit": origin_meta.get("code_commit", git_commit()), "status": "completed",
        })
    return rows


def history(split="test"):
    suffix = "" if split == "test" else "_development"
    base = rq.load_config()
    results = read_csv(RESULTS / f"RQ1_per_subject{suffix}.csv")
    source = rq1_source(base)
    for row in results:
        method, subject = row["method"], row["subject_id"]
        path = rq.project_path(row["reconstruction_path"])
        g = prepared(subject, 2)
        info = {}
        fit = {}
        if method != "sinc":
            log_dir = LOGS / row["run_id"]
            info = rq.read_json(log_dir / ("meta.json" if method == "frozen" else "inference.json"))
            fit = rq.read_json(log_dir / "meta.json") if method in ("adapted", "scratch") else {}
            if rq.sha256_file(rq.project_path(row["checkpoint_path"])) != row["checkpoint_sha256"]:
                raise ValueError(f"Historic checkpoint hash mismatch for {row['run_id']}")
            if not path.exists():
                restored = rq.measured_inference(
                    run_id=f"stage2_restore_{row['run_id']}", method=method, subject=subject,
                    checkpoint=rq.project_path(row["checkpoint_path"]), device=gpu(), cfg=base,
                )
                if restored["reconstruction_sha256"] != info["reconstruction_sha256"]:
                    raise ValueError(f"Replayed reconstruction differs from archived RQ1 run {row['run_id']}")
                row["reconstruction_path"] = restored["reconstruction"]
                path = rq.project_path(restored["reconstruction"])
        if (row["config_id"] != rq.config_id(base) or info.get("g_sha256", g["g_sha256"]) != g["g_sha256"]
                or rq.sha256_file(path) != info.get("reconstruction_sha256", g["g_sha256"])):
            raise ValueError(f"Historic RQ1 lineage mismatch for {row['run_id']}")
        row.update(
            scale=2, status="reused", input_sha256=g["g_sha256"],
            source_checkpoint_sha256=source["checkpoint_best_sha256"] if method in ("adapted", "frozen") else "",
            initial_weights_sha256=fit.get("init_weights_sha256", info.get("weights_sha256_before", "")),
            reconstruction_sha256=info.get("reconstruction_sha256", g["g_sha256"]),
            code_commit="d3ee7cb",
        )
    return results


def statistics(rows, pairs):
    """Summarize and pair by subject within each scale, then pair gain changes."""
    by = {(int(row["scale"]), row["method"], row["subject_id"]): row for row in rows}
    summary, paired_stats, individual = [], [], []
    for scale, method in sorted({(s, m) for s, m, _ in by}):
        subset = [row for (s, m, _), row in by.items() if s == scale and m == method]
        for metric in (*METRICS, "source_training_time", "target_training_time", "inference_time", "peak_gpu_memory"):
            values = np.array([float(row[metric]) for row in subset])
            summary.append({"scale": scale, "method": method, "metric": metric, "n": len(values),
                            "mean": values.mean(), "sd": values.std(ddof=1) if len(values) > 1 else "",
                            "median": np.median(values)})

    def collect(scale, name, metric, values):
        ids = sorted(values)
        diff = np.array([values[subject] for subject in ids])
        sd = diff.std(ddof=1) if len(diff) > 1 else np.nan
        paired_stats.append({
            "scale": scale, "contrast": name, "metric": metric, "n": len(diff),
            "mean_improvement": diff.mean(), "sd": sd, "median": np.median(diff),
            "min": diff.min(), "max": diff.max(), "wins": np.count_nonzero(diff > 0),
            "ties": np.count_nonzero(diff == 0), "losses": np.count_nonzero(diff < 0),
            "cohen_dz": diff.mean() / sd if sd > 0 else "",
            "wilcoxon_p": wilcoxon(diff).pvalue if len(diff) >= 5 and np.any(diff) else "",
        })
        individual.extend({"scale": scale, "contrast": name, "metric": metric,
                           "subject_id": subject, "improvement": values[subject]} for subject in ids)

    gains = {}
    for scale in sorted({s for s, _, _ in by}):
        for method, baseline in pairs:
            subjects = {sid for s, m, sid in by if s == scale and m == method and (scale, baseline, sid) in by}
            if not subjects:
                continue
            name = f"{method} - {baseline}"
            for metric in METRICS:
                sign = 1 if metric in HIGHER_IS_BETTER else -1
                gain = {sid: sign * (float(by[scale, method, sid][metric]) - float(by[scale, baseline, sid][metric]))
                        for sid in subjects}
                gains[scale, name, metric] = gain
                collect(scale, name, metric, gain)
    for _, name, metric in [key for key in gains if key[0] == 4 and (2, *key[1:]) in gains]:
        low, high = gains[2, name, metric], gains[4, name, metric]
        collect("4-2", name, metric, {s: high[s] - low[s] for s in low.keys() & high.keys()})
    return summary, paired_stats, individual


def export(question, rows, pairs):
    for name, table in zip(("summary", "paired_comparison", "paired_differences"), statistics(rows, pairs)):
        write_csv(RESULTS / f"{question}_{name}.csv", table)
    fields = dict.fromkeys(key for row in rows for key in row)
    write_csv(RESULTS / f"{question}_per_subject.csv",
              [{key: row.get(key, "") for key in fields} for row in rows])


def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 2 uses the existing CUDA environment")
    return torch.device("cuda")
