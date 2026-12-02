"""Build the training summary and append-only attempt registry from run logs."""

import csv

from empirical_study.scripts.rq1_common import PROJECT_ROOT, STUDY_ROOT, project_path, read_json

TRAIN_FIELDS = (
    "run_id", "role", "subject", "seed", "max_steps", "best_step",
    "initial_val_l1", "best_val_l1", "last_val_l1", "train_seconds",
    "peak_gpu_mb", "n_params", "init_checkpoint", "init_checkpoint_sha256",
    "init_weights_sha256", "final_weights_sha256", "checkpoint_best",
    "checkpoint_best_sha256", "config_id", "log_path", "status",
)
REG_FIELDS = (
    "run_id", "event", "role", "subject", "config_id", "g_path", "g_sha256",
    "checkpoint_best", "checkpoint_best_sha256", "reconstruction", "status", "error",
    "log_path",
)


def table(path, fields, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    logs = STUDY_ROOT / "logs"
    training, registry = [], []
    for directory in sorted(p for p in logs.iterdir() if p.is_dir()):
        for path in sorted(directory.glob("*.json")):
            meta = read_json(path)
            if "run_id" not in meta:
                continue
            if path.name == "meta_running.json" and (directory / "meta.json").exists():
                continue
            item = {**meta, "log_path": path.relative_to(PROJECT_ROOT).as_posix()}
            item["event"] = path.stem
            if "_archived_" in directory.name:
                item["run_id"] = directory.name
                if item.get("checkpoint_best"):
                    ckpt = project_path(item["checkpoint_best"])
                    archived = ckpt.parent.with_name(directory.name) / ckpt.name
                    item["checkpoint_best"] = archived.relative_to(PROJECT_ROOT).as_posix()
            if path.name == "meta_running.json" and list(directory.glob("failure_*.json")):
                item["status"] = "interrupted"
            if meta.get("attempt_id"):
                item["run_id"] = meta["attempt_id"]
            if path.name == "inference.json":
                item["run_id"] += "_inference"
            if meta.get("role") in ("source", "adapted", "scratch") and path.name == "meta.json":
                training.append(item)
            registry.append(item)

    results = STUDY_ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    for path in sorted(results.glob("RQ1_per_subject*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] == "sinc":
                    registry.append({
                        "run_id": row["run_id"], "event": "interpolation",
                        "role": "sinc", "subject": row["subject_id"],
                        "status": "completed", "config_id": row["config_id"],
                        "reconstruction": row["reconstruction_path"],
                        "log_path": path.relative_to(PROJECT_ROOT).as_posix(),
                    })
    # A development smoke result and its full batch contain the same Sinc run.
    by_event = {(row["run_id"], row["event"]): row for row in registry}
    table(results / "RQ1_training_summary.csv", TRAIN_FIELDS, training)
    table(results / "RQ1_experiment_registry.csv", REG_FIELDS, by_event.values())
    print(f"Registry: {len(by_event)} events, {len(training)} completed fits")


if __name__ == "__main__":
    main()
