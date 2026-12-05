"""Audit cohort independence, run lineage, and completeness of Stage 4 artifacts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_stage4 import TIMING_EXCLUSIONS, analysis, load_metrics
from empirical_study.scripts.prepare_stage3 import lr_path
from empirical_study.scripts.prepare_stage4 import MANIFEST, RESULTS, SPLIT
from empirical_study.scripts.run_stage4 import result_path
from empirical_study.scripts.stage2_common import LOGS, read_csv
from empirical_study.scripts.stage4_plan import FIT_METHODS, LOCK, MATRIX


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cohort_audit():
    private = rq.read_json(SPLIT)
    manifest = {r["subject_id"]: r for r in read_csv(MANIFEST)}
    accepted = {alias: row for alias, row in manifest.items() if row["qc_status"] == "pass"}
    numeric = {alias: private["subjects"][alias].split("-")[0] for alias in accepted}
    require(len(numeric) == len(set(numeric.values())) == 38, "Cohorts overlap or do not total 38")
    require(len({r["sha256"] for r in accepted.values()}) == len(accepted),
            "Duplicate admitted file content")
    require(Counter(r["center"] for r in accepted.values() if r["cohort"] == "new") ==
            {"HH": 8, "Guys": 8, "IOP": 8}, "New center counts differ")
    require(Counter(accepted[a]["center"] for a in private["source_targets"]) ==
            {"HH": 4, "Guys": 4, "IOP": 4}, "Supplemental target center counts differ")
    forbidden = set(private["historical_subject_ids_excluded"])
    for alias, row in accepted.items():
        if row["cohort"] == "new" or alias in ("B", "C"):
            require(numeric[alias] not in forbidden, f"Previously used subject in new cohort: {alias}")
        require(rq.sha256_file(rq.hr_path_for(private["subjects"][alias])) == row["sha256"],
                f"Frozen source file changed: {alias}")
    require(set(private["source_targets"]) <= set(private["new"]), "A source target is outside validation")
    return private


def lineage_audit(matrix, private):
    origins = defaultdict(list)
    supplements = defaultdict(list)
    fits = Counter()
    failure_counts = Counter()
    for row in matrix:
        cohort, alias, cell, method = (row[k] for k in ("cohort", "subject_id", "cell", "method"))
        if row["status"] != "completed":
            if row["status"] == "failed":
                require(bool(row["failure"]), f"Missing failure reason for {row['matrix_id']}")
                failure_counts[cohort] += 1
            continue
        run = row["run_id"]
        logs = LOGS / run
        origin = rq.read_json(logs / "stage4_origin.json")
        require(origin["job"] == row["matrix_id"] and origin["seed"] == int(row["seed"])
                and origin["source"] == row["source_checkpoint_sha256"], f"Run provenance mismatch: {run}")
        fit = {}
        if method in FIT_METHODS:
            fit = rq.read_json(logs / "meta.json")
            require(fit["status"] == "completed" and fit["subject"] == private["subjects"][alias]
                    and fit["max_steps"] == int(row["steps"]) and fit["g_sha256"] == origin["input"]
                    and (fit["init_checkpoint_sha256"] or "") == origin["source"]
                    and fit["seed"] == int(row["seed"]), f"Training provenance mismatch: {run}")
            require(rq.sha256_file(rq.project_path(fit["checkpoint_best"])) == fit["checkpoint_best_sha256"],
                    f"Weight checksum mismatch: {run}")
            steps = read_csv(logs / "val.csv")
            require(int(steps[-1]["global_step"]) == int(row["steps"]), f"Incomplete updates: {run}")
            fits[cohort] += 1
        if method == "source":
            continue
        metrics = rq.read_json(result_path(row))["metrics"]
        require(metrics["input_sha256"] == origin["input"], f"Evaluation changed observation: {run}")
        require(rq.sha256_file(rq.project_path(metrics["reconstruction_path"])) == metrics["reconstruction_sha256"],
                f"Reconstruction content mismatch: {run}")
        if method != "sinc":
            info = rq.read_json(logs / ("meta.json" if method == "frozen" else "inference.json"))
            require(info["weights_unchanged"] and metrics["checkpoint_sha256"] == info["checkpoint_best_sha256"],
                    f"Inference checkout mismatch: {run}")
        if cohort == "new":
            origins[alias, cell].append((method, origin, fit))
        else:
            supplements[alias, row["source"]].append((method, origin))

    for (alias, cell), entries in origins.items():
        require(len({r["input"] for _, r, _ in entries}) == 1, f"Observation mismatch: {alias}/{cell}")
        require(len({r["coarse"] for _, r, _ in entries}) == 1, f"Coarse LR mismatch: {alias}/{cell}")
        learned = {m: f for m, _, f in entries}
        if {"legacy", "matched"} <= set(learned):
            require(learned["legacy"]["init_weights_sha256"] == learned["matched"]["init_weights_sha256"],
                    f"Physical initialization mismatch: {alias}/{cell}")
    for alias in private["new"]:
        if (alias, "no_gap") in origins and (alias, "with_gap") in origins:
            meta = [rq.read_json(lr_path(private["subjects"][alias], cell).parent / "acquisition.json")
                    for cell in ("no_gap", "with_gap")]
            require(meta[0]["sample_centers_native_voxels"] == meta[1]["sample_centers_native_voxels"]
                    and meta[0]["coarse_affine"] == meta[1]["coarse_affine"],
                    f"Gap settings changed sampling grid: {alias}")
    for (alias, source), entries in supplements.items():
        require(all(r["input"] == origins[alias, "r2"][0][1]["input"] for _, r in entries),
                f"Supplement changed the validation input: {alias}/{source}")
        require(len({r["source"] for _, r in entries}) == 1, f"Supplement source mismatch: {alias}/{source}")
    return fits, failure_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    lock = rq.read_json(LOCK)
    matrix = read_csv(MATRIX)
    require(len({r["matrix_id"] for r in matrix}) == len(matrix) == 650, "Matrix count or uniqueness mismatch")
    private = cohort_audit()
    for name, digest in lock["historical_results_sha256"].items():
        require(rq.sha256_file(RESULTS / name) == digest, f"Historical artifact changed: {name}")
    for name, digest in lock["stage_code_sha256"].items():
        require(rq.sha256_file(rq.PROJECT_ROOT / name) == digest, f"Frozen code changed: {name}")
    fits, failures = lineage_audit(matrix, private)
    main_rows, extra = load_metrics()
    exclusions = read_csv(TIMING_EXCLUSIONS)
    matrix_by_id = {row["matrix_id"]: row for row in matrix}
    for exclusion in exclusions:
        row = matrix_by_id[exclusion["matrix_id"]]
        if row["status"] == "completed":
            measure = main_rows[row["subject_id"], row["cell"], row["method"]]
            require(measure["fit_time_excluded"] and measure["target_training_time"] != "",
                    f"Timing exclusion lost its raw record: {row['matrix_id']}")
    if not args.partial:
        require(not any(r["status"] in ("planned", "running") for r in matrix), "Unattempted cells remain")
        require(len(main_rows) + failures["new"] == 576, "Primary metric count differs")
        missing_source_jobs = sum(r["method"] == "source" and r["status"] == "failed"
                                  for r in matrix if r["cohort"] == "supplement")
        require(len(extra) + failures["supplement"] - missing_source_jobs == 48,
                "Supplemental metric count differs")
        summary = read_csv(RESULTS / "stage4_paired_statistics.csv")
        primary = [r for r in summary if r["primary"] == "True" and r["cohort"] == "new"]
        require(len(primary) == 10, "Primary Holm family must have ten contrasts")
        reproduced, _, _ = analysis(main_rows, lock)
        require(len(summary) == len(reproduced), "Paired statistic row count differs")
        for saved, recomputed in zip(summary, reproduced):
            require(saved == {k: str(value) for k, value in recomputed.items()},
                    f"Paired statistics did not reproduce: {saved['cohort']}/{saved['contrast']}/{saved['metric']}")
        if not failures:
            require(dict(fits) == {"new": 288, "supplement": 26}, "Fit counts differ")
            require(all(r["n"] == "24" and r["holm_p"] for r in primary), "Incomplete primary contrasts")
            for cell in ("no_gap", "with_gap"):
                fit_time = next(row for row in summary if row["cohort"] == "new"
                                and row["contrast"] == f"{cell}_wdsr_edsr"
                                and row["metric"] == "target_training_time")
                excluded_subjects = {row["subject_id"] for exclusion in exclusions
                                     if (row := matrix_by_id[exclusion["matrix_id"]])["cell"] == cell
                                     and row["cohort"] == "new"}
                require(int(fit_time["n"]) == 24 - len(excluded_subjects),
                        f"Wrong complete-case count for {cell} fit timing")
        root = rq.STUDY_ROOT / "figures" / "stage4"
        figures = sorted(root.glob("fig*.png")) + sorted((root / "qualitative").glob("fig*.png"))
        require(len(figures) == 7 or failures, "Expected all seven figure pairs")
        for path in figures:
            with Image.open(path) as picture:
                require(min(picture.info.get("dpi", [0, 0])) >= 299.9, f"PNG resolution low: {path.name}")
            with Path(path.with_suffix(".pdf")).open("rb") as pdf:
                require(pdf.read(5) == b"%PDF-", f"PDF invalid: {path.name}")
    print(f"Audited {len(matrix)} cells, {dict(fits)} completed fits, {len(main_rows)} primary measurements "
          f"and {len(extra)} supplemental measurements; documented failures {dict(failures)}.")


if __name__ == "__main__":
    main()
