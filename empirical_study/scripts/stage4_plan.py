"""Recover the experimental matrix and verify its historical inputs."""

import hashlib
import json
from collections import Counter

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts import run_stage3 as s3
from empirical_study.scripts.eval_rq1 import write_csv
from empirical_study.scripts.prepare_stage4 import BASELINE, LOCAL, MANIFEST, RESULTS, SEED, SPLIT
from empirical_study.scripts.prepare_stage3 import spec
from empirical_study.scripts.stage2_common import LOGS, read_csv, rq1_source, run_id, stage_config

LOCK = rq.STUDY_ROOT / "configs" / "stage4_frozen.json"
MATRIX = RESULTS / "stage4_run_matrix.csv"
HISTORICAL_QUESTIONS = ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5")
FIT_METHODS = {"adapted", "scratch", "wavelet", "fourier", "legacy", "matched", "wdsr", "source"}
TOLERANCE = {"psnr": 1e-6, "ssim": 1e-8, "hfen": 1e-8, "hf_complex_error": 1e-8,
             "hf_energy_relative_error": 1e-8}

# Explicit signs for differences, with the default interpreted in raw metric
# units. HFEN and spectral errors are sign-flipped when counting improvements.
CONTRASTS = (
    ("RQ1", "r2_adapted_frozen", (("r2", "adapted", 1), ("r2", "frozen", -1)), True),
    ("RQ1", "r2_adapted_scratch", (("r2", "adapted", 1), ("r2", "scratch", -1)), True),
    ("RQ1", "r2_scratch_sinc", (("r2", "scratch", 1), ("r2", "sinc", -1)), False),
    ("RQ1", "r2_frozen_sinc", (("r2", "frozen", 1), ("r2", "sinc", -1)), False),
    ("RQ2", "scale_interaction", (("r4", "adapted", 1), ("r4", "frozen", -1),
                                 ("r2", "adapted", -1), ("r2", "frozen", 1)), True),
    ("RQ2", "r4_adapted_frozen", (("r4", "adapted", 1), ("r4", "frozen", -1)), False),
    ("RQ2", "r4_adapted_scratch", (("r4", "adapted", 1), ("r4", "scratch", -1)), False),
    ("RQ2", "r4_scratch_sinc", (("r4", "scratch", 1), ("r4", "sinc", -1)), False),
    ("RQ2", "r4_frozen_sinc", (("r4", "frozen", 1), ("r4", "sinc", -1)), False),
    ("RQ3", "haar_l1", (("r2", "wavelet", 1), ("r2", "adapted", -1)), True),
    ("RQ3", "fourier_l1", (("r2", "fourier", 1), ("r2", "adapted", -1)), True),
    ("RQ4", "no_gap_matched_legacy", (("no_gap", "matched", 1), ("no_gap", "legacy", -1)), True),
    ("RQ4", "with_gap_matched_legacy", (("with_gap", "matched", 1), ("with_gap", "legacy", -1)), True),
    ("RQ4", "gap_interaction", (("with_gap", "matched", 1), ("with_gap", "legacy", -1),
                               ("no_gap", "matched", -1), ("no_gap", "legacy", 1)), True),
    *((("RQ4", f"{cell}_{method}_sinc", ((cell, method, 1), (cell, "sinc", -1)), False)
      for cell in ("no_gap", "with_gap") for method in ("matched", "legacy"))),
    ("RQ5", "no_gap_wdsr_edsr", (("no_gap", "wdsr", 1), ("no_gap", "matched", -1)), True),
    ("RQ5", "with_gap_wdsr_edsr", (("with_gap", "wdsr", 1), ("with_gap", "matched", -1)), True),
)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cell_for(row):
    return row.get("condition") or f"r{int(float(row['scale']))}"


def historical():
    by_key, used = {}, {}
    for question in HISTORICAL_QUESTIONS:
        for row in read_csv(RESULTS / f"{question}_per_subject.csv"):
            key = (row["subject_id"], cell_for(row), row["method"])
            if key in by_key:
                previous = by_key[key]
                fields = ("run_id", "config_id", "checkpoint_sha256", "psnr", "ssim", "hfen")
                if any(previous[field] != row[field] for field in fields):
                    raise ValueError(f"Historical shared result differs: {key}/{question}")
            by_key[key] = {**by_key.get(key, {}), **row}
            used.setdefault(key, set()).add(question)
    for row in read_csv(RESULTS / "frequency_metrics.csv"):
        key = (row["subject_id"], cell_for(row), row["method"])
        if key in by_key:
            if row["run_id"] != by_key[key]["run_id"]:
                raise ValueError(f"Historical spectrum lineage differs: {key}")
            by_key[key].update(row)
    return by_key, used


def contract():
    base = rq.load_config()
    rq1 = rq.require_frozen(base)
    r4, _ = stage_config("rq2")
    r3, _ = stage_config("rq3")
    cfg_root = rq.STUDY_ROOT / "configs"
    lock_r4 = rq.read_json(cfg_root / "rq2_frozen.json")
    lock_r3 = rq.read_json(cfg_root / "rq3_frozen.json")
    s3_lock = rq.read_json(cfg_root / "stage3_frozen.json")
    s3_spec = spec()
    historical_code = s3.code_fingerprint()
    if (rq.config_id(r4) != lock_r4["config_id"] or rq.config_id(r3) != lock_r3["config_id"]
            or s3_lock["spec"] != s3_spec or s3_lock["code_sha256"] != historical_code):
        raise ValueError("Current historical configuration or acquisition code differs from its freeze")
    source2 = rq1_source(base)
    original = rq.split_lists(base)["source"][0]
    source4 = rq.read_json(LOGS / run_id("rq2", "source", original, r4) / "meta.json")
    if (source2["checkpoint_best_sha256"] != lock_r3["source_checkpoint_sha256"]
            or source4["checkpoint_best_sha256"] != lock_r4["source_checkpoint_sha256"]
            or rq.sha256_file(rq.project_path(source4["checkpoint_best"])) != lock_r4["source_checkpoint_sha256"]):
        raise ValueError("Historical source checkpoint differs from its frozen lineage")
    cfgs = {("r2", method): base for method in ("sinc", "frozen", "scratch", "adapted")}
    cfgs.update({("r2", method): r3 for method in lock_r3["weights"]})
    cfgs.update({("r4", method): r4 for method in ("sinc", "frozen", "scratch", "adapted")})
    cfgs.update({(cell, method): s3.config_for(base, s3_spec, cell, method)
                 for cell in s3_spec["conditions"] for method in s3.METHODS})
    return cfgs, {"r2": source2, "r4": source4}, lock_r3["weights"], s3_spec


def plan():
    local = rq.read_json(SPLIT)
    if rq.sha256_file(MANIFEST) != local["manifest_sha256"]:
        raise ValueError("Subject manifest differs from the frozen cohort")
    cfgs, sources, weights, _ = contract()
    old, used = historical()
    templates = {}
    for (_, cell, method), questions in used.items():
        key = cell, method
        if key in templates and templates[key] != questions:
            raise ValueError(f"Historical RQ matrix is incomplete: {key}")
        templates[key] = questions
    if set(templates) != set(cfgs):
        raise ValueError("Historical method rows and frozen configurations differ")
    roles = rq.split_lists(rq.load_config())
    if set(old) != {(name, *key) for name in roles["test"] for key in templates}:
        raise ValueError("Original cohort matrix is incomplete")
    code_paths = ("stage4_plan.py", "prepare_stage4.py", "run_stage4.py", "prepare_stage2.py",
                  "frequency_losses.py", "stage2_common.py")
    files = {**s3.code_fingerprint(), **{
        f"empirical_study/scripts/{name}": rq.sha256_file(rq.STUDY_ROOT / "scripts" / name)
        for name in code_paths}}
    history_files = [*(f"{q}_per_subject.csv" for q in HISTORICAL_QUESTIONS), "frequency_metrics.csv",
                     "RQ1_experiment_registry.csv", "stage2_experiment_registry.csv", "stage3_experiment_registry.csv"]
    lock = {
        "baseline_commit": BASELINE, "manifest_sha256": local["manifest_sha256"],
        "cohort_private_sha256": rq.sha256_file(SPLIT), "stage_code_sha256": files,
        "historical_results_sha256": {name: rq.sha256_file(RESULTS / name) for name in history_files},
        "configuration_sha256": {p.name: rq.sha256_file(p) for p in
                                 (rq.STUDY_ROOT / "configs").iterdir() if p.is_file() and p != LOCK},
        "source_checkpoint_sha256": {cell: meta["checkpoint_best_sha256"] for cell, meta in sources.items()},
        "conditions": {f"{cell}/{method}": {"config": rq.config_id(cfgs[cell, method]),
                                           "questions": sorted(questions)}
                       for (cell, method), questions in templates.items()},
        "weights": weights, "selection_seed": SEED, "bootstrap_seed": SEED + 2,
        "bootstrap_draws": 10000, "ties": TOLERANCE,
        "report_metrics": list(TOLERANCE), "contrasts": CONTRASTS,
        "multiplicity": "Holm across the ten new-cohort primary PSNR contrasts",
    }
    lock = json.loads(json.dumps(lock, sort_keys=True))
    if LOCK.exists():
        if rq.read_json(LOCK) != lock:
            raise ValueError("Historical files, Stage 4 code, or protocol differ from the frozen plan")
    else:
        rq.write_json(LOCK, lock)
    rows = []

    def add(alias, cell, method, questions, *, source="", reused="", cohort="new", previous=""):
        name = local["subjects"][alias]
        cfg = cfgs.get((cell, method), cfgs["r2", "adapted"])
        training = cfg["training"]
        steps = (training["source_steps"] if method == "source" else training["target_steps"]
                 if method in FIT_METHODS else 0)
        seed = training["seed"] if method == "source" else rq.per_subject_seed(training["seed"], name)
        rows.append({
            "cohort": cohort, "subject_id": alias, "cell": cell, "method": method,
            "questions": "|".join(sorted(questions)), "source": source, "seed": seed,
            "base_config_id": rq.config_id(cfg), "steps": steps,
            "auxiliary_weight": weights.get(method, 0), "reused_from": reused,
            "source_checkpoint_sha256": sources[cell]["checkpoint_best_sha256"] if source == "A" else "",
            "matrix_id": f"{cohort}/{alias}/{cell}/{method}/{source or '-'}",
            "run_id": previous, "status": "reused" if reused else "planned", "failure": "",
        })

    for alias, name in local["subjects"].items():
        if alias not in local["new"] and name not in roles["test"]:
            continue
        for (cell, method), questions in sorted(templates.items()):
            original = old.get((name, cell, method), {})
            source = "A" if method in ("frozen", "adapted", "wavelet", "fourier") else ""
            add(alias, cell, method, questions, source=source, reused=original.get("run_id", ""),
                previous=original.get("run_id", ""), cohort="original" if original else "new")
    for source in local["sources"]:
        if source != "A":
            add(source, "r2", "source", ("RQ1 supplement",), source=source, cohort="supplement")
        for target in local["source_targets"]:
            for method in ("frozen", "adapted"):
                reused = f"new/{target}/r2/{method}/A" if source == "A" else ""
                add(target, "r2", method, ("RQ1 supplement",), source=source, reused=reused, cohort="supplement")
    if MATRIX.exists():
        previous = {row["matrix_id"]: row for row in read_csv(MATRIX)}
        for row in rows:
            if row["matrix_id"] in previous:
                saved = previous[row["matrix_id"]]
                for key in ("run_id", "status", "failure", "source_checkpoint_sha256"):
                    row[key] = saved[key]
    write_csv(MATRIX, rows)
    print(f"Frozen protocol {sha(lock)}", flush=True)
    for cohort in ("original", "new", "supplement"):
        subset = [r for r in rows if r["cohort"] == cohort]
        print(cohort, dict(Counter(r["status"] for r in subset)),
              f"new fits {sum(bool(r['steps']) and not r['reused_from'] for r in subset)}", flush=True)
    return lock, rows
