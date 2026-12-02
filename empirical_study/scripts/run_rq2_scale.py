"""Run RQ2 r=4 development and the paired formal cohort."""

import argparse
from datetime import datetime, timezone

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.stage2_common import (
    LOGS, RESULTS, evaluate, export, fit, gpu, history, infer, stage_config,
)
from empirical_study.scripts.eval_rq1 import write_csv

PAIRS = [("scratch", "sinc"), ("frozen", "sinc"), ("adapted", "frozen"), ("adapted", "scratch")]
LOCK = rq.STUDY_ROOT / "configs" / "rq2_frozen.json"


def run(pilot_only=False):
    cfg, spec = stage_config("rq2")
    split = rq.split_lists(cfg)
    pilots = spec["pilot_subjects"]
    if not pilots or not set(pilots) <= set(split["development"]):
        raise ValueError("RQ2 smoke-test subjects must be from the development split")
    device = gpu()
    source = fit("rq2", "source", split["source"][0], cfg, device)
    planned = {"config_id": rq.config_id(cfg), "scale": int(cfg["data"]["r"]),
               "test_subjects": split["test"], "pilot_subjects": pilots,
               "source_checkpoint_sha256": source["checkpoint_best_sha256"]}

    def run_subjects(subjects, group):
        all_fits = {}
        for subject in subjects:
            all_fits[subject] = {
                "adapted": fit("rq2", "adapted", subject, cfg, device, source),
                "scratch": fit("rq2", "scratch", subject, cfg, device),
            }
        all_rows = []
        for subject in subjects:
            print(f"[evaluate r=4/{group}] {subject}", flush=True)
            path = LOGS / "stage2_evaluations" / f"rq2_r4_{group}_{subject}.json"
            fits = all_fits[subject]
            recon = {"sinc": {}}
            recon.update({m: infer("rq2", m, subject, cfg, device, source, fits.get(m))
                          for m in ("frozen", "adapted", "scratch")})
            if (recon["frozen"]["weights_sha256_before"] != fits["adapted"]["init_weights_sha256"]
                    or fits["adapted"]["seed"] != fits["scratch"]["seed"]):
                raise ValueError("Paired initialization or sample order guard failed")
            fingerprint = {
                "config_id": rq.config_id(cfg), "source_hash": source["checkpoint_best_sha256"],
                "reconstructions": {m: meta.get("reconstruction_sha256") for m, meta in recon.items()},
            }
            if path.exists():
                saved = rq.read_json(path)
                if saved["fingerprint"] != fingerprint:
                    raise ValueError(f"Cached RQ2 evaluation inputs differ: {subject}")
                rows = saved["rows"]
            else:
                try:
                    rows = evaluate("rq2", subject, cfg, recon, fits, source)
                except (Exception, KeyboardInterrupt) as exc:
                    rq.record_failure(f"rq2_eval_{group}_{subject}", "evaluation", subject, exc)
                    raise
                rq.write_json(path, {"fingerprint": fingerprint, "rows": rows})
            all_rows.extend(rows)
        return all_rows

    if LOCK.exists():
        lock = rq.read_json(LOCK)
        if not all(lock.get(key) == value for key, value in planned.items()):
            raise ValueError("RQ2 inputs differ from the frozen protocol")
    else:
        pilot = run_subjects(pilots, "development")
        dev_csv = RESULTS / "RQ2_development_smoke.csv"
        write_csv(dev_csv, pilot)
        rq.write_json(LOCK, {**planned, "pilot_results_sha256": rq.sha256_file(dev_csv),
                            "frozen_utc": datetime.now(timezone.utc).isoformat()})
        print("RQ2 r=4 configuration frozen after four-method smoke test", flush=True)
    if not pilot_only:
        export("RQ2", history() + run_subjects(split["test"], "test"), PAIRS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true")
    run(parser.parse_args().pilot_only)


if __name__ == "__main__":
    main()
