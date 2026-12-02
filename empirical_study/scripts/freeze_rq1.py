"""Freeze the RQ1 configuration after the four-method development runs."""

import csv
from datetime import datetime, timezone

from empirical_study.scripts.eval_rq1 import METHODS, table_path
from empirical_study.scripts.rq1_common import (
    FREEZE_PATH, config_id, load_config, read_json, sha256_file, split_lists, write_json,
)


def main():
    cfg = load_config()
    lists = split_lists(cfg)
    dev = table_path("per_subject", "development")
    with dev.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(subject, method) for subject in lists["development"] for method in METHODS}
    if {(row["subject_id"], row["method"]) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Development results must cover all development subjects and all four methods.")
    if {row["config_id"] for row in rows} != {config_id(cfg)}:
        raise ValueError("Development results were generated under another configuration.")
    lock = {
        "config_id": config_id(cfg),
        "development_results_sha256": sha256_file(dev),
        "source_steps": cfg["training"]["source_steps"],
        "target_steps": cfg["training"]["target_steps"],
        "test_subjects": lists["test"],
    }
    if FREEZE_PATH.exists():
        existing = read_json(FREEZE_PATH)
        if all(existing.get(key) == lock[key] for key in ("config_id", "source_steps", "target_steps", "test_subjects")):
            print(f"Already frozen: {lock['config_id']}")
            return
        raise ValueError("An existing formal protocol lock differs from the current configuration.")
    lock["frozen_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(FREEZE_PATH, lock)
    print(f"Frozen {lock['config_id']} before formal test runs")


if __name__ == "__main__":
    main()
