"""Train, reconstruct and evaluate the development or test cohort."""

import argparse
from datetime import datetime, timezone

from empirical_study.scripts import train_rq1
from empirical_study.scripts.eval_rq1 import run_evaluation
from empirical_study.scripts.rq1_common import (
    STUDY_ROOT, config_id, load_config, require_frozen, split_lists, write_json,
)
from empirical_study.scripts.summarize_runs import main as summarize_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("development", "test"))
    parser.add_argument("--first-only", action="store_true", help="Development smoke test")
    args = parser.parse_args()

    cfg = load_config()
    if args.split == "test":
        if args.first_only:
            parser.error("--first-only applies to development")
        require_frozen(cfg)

    subjects = split_lists(cfg)[args.split]
    if args.first_only:
        subjects = subjects[:1]
    run_id = datetime.now(timezone.utc).strftime(f"batch_{args.split}_%Y%m%dT%H%M%S%fZ")
    manifest_path = STUDY_ROOT / "logs" / "batches" / f"{run_id}.json"
    manifest = {"run_id": run_id, "split": args.split, "subjects": subjects,
                "config_id": config_id(cfg), "status": "running"}
    write_json(manifest_path, manifest)
    try:
        train_rq1.main(["--role", "source"])
        for subject in subjects:
            for role in ("frozen", "adapted", "scratch"):
                train_rq1.main(["--role", role, "--subject", subject])
        run_evaluation(args.split, subjects)
        manifest["status"] = "completed"
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(manifest_path, manifest)
        summarize_runs()


if __name__ == "__main__":
    main()
