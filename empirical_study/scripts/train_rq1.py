"""Train one RQ1 model (source / adapted / scratch) or run frozen inference.

Examples::

    # 1) source model theta_A (IXI002)
    python empirical_study/scripts/train_rq1.py --role source

    # 2) frozen application of theta_A to a target
    python empirical_study/scripts/train_rq1.py --role frozen --subject IXI014-HH-1236-T1

    # 3) target-specific adaptation
    python empirical_study/scripts/train_rq1.py --role adapted --subject IXI014-HH-1236-T1

    # 4) target-only training from random init
    python empirical_study/scripts/train_rq1.py --role scratch --subject IXI014-HH-1236-T1

The script refuses to overwrite a completed run unless --force is given.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from empirical_study.scripts.rq1_common import (  # noqa: E402
    STUDY_ROOT, config_id, frozen_inference, load_config, per_subject_seed,
    project_path, read_json, record_failure, require_frozen, sha256_file, split_lists,
    train_self_supervised,
)


def source_checkpoint(cfg: dict, steps: int, seed: int) -> Path:
    run_id = f"source_{split_lists(cfg)['source'][0]}_s{steps}_seed{seed}"
    return STUDY_ROOT / "results" / "checkpoints" / run_id / "best.pt"


def reuse_completed(run_id, cfg, force=False):
    log_dir = STUDY_ROOT / "logs" / run_id
    meta = log_dir / "meta.json"
    checkpoint_dir = STUDY_ROOT / "results" / "checkpoints" / run_id
    if meta.exists() and not force:
        value = read_json(meta)
        if value.get("config_id") == config_id(cfg):
            checkpoint = project_path(value["checkpoint_best"])
            if checkpoint.exists():
                if sha256_file(checkpoint) != value["checkpoint_best_sha256"]:
                    raise ValueError(f"Invalid checkpoint for {run_id}")
                if "reconstruction" not in value or project_path(value["reconstruction"]).exists():
                    print(f"[skip] {run_id} already completed", flush=True)
                    return True
        elif "config_id" in value:
            raise ValueError(f"Configuration changed for {run_id}; use --force to archive it")
    if log_dir.exists() or checkpoint_dir.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        for path in (log_dir, checkpoint_dir):
            if path.exists():
                path.rename(path.with_name(f"{run_id}_archived_{timestamp}"))
    return False


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="RQ1 training / frozen inference")
    p.add_argument("--role", required=True, choices=["source", "adapted", "scratch", "frozen"])
    p.add_argument("--subject", default=None, help="required except for source")
    p.add_argument("--steps", type=int, default=None,
                   help="training steps; default source_steps for source, target_steps otherwise")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    lists = split_lists(cfg)
    base_seed = int(cfg["training"]["seed"])
    source_subject = lists["source"][0]
    source_steps = int(cfg["training"]["source_steps"])
    target_steps = int(cfg["training"]["target_steps"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    if args.role == "source":
        subject = args.subject or source_subject
        if subject != source_subject:
            raise SystemExit(f"source subject must be {source_subject}")
        steps = args.steps if args.steps is not None else source_steps
        seed = args.seed if args.seed is not None else base_seed
        run_id = f"source_{subject}_s{steps}_seed{seed}"
        if reuse_completed(run_id, cfg, args.force):
            return 0
        try:
            meta = train_self_supervised(
                run_id=run_id, subject=subject, init_checkpoint=None,
                max_steps=steps, seed=seed, device=device, cfg=cfg, role="source",
            )
        except (Exception, KeyboardInterrupt) as e:
            record_failure(run_id, "source", subject, e)
            raise
        print(f"source done: best step {meta['best_step']}, val L1 {meta['best_val_l1']:.6f}")
        return 0

    if not args.subject:
        raise SystemExit("--subject is required for adapted/scratch/frozen")

    subject = args.subject
    if subject not in lists["development"] + lists["test"]:
        raise SystemExit("Target must be a development or test subject")
    if subject in lists["test"]:
        require_frozen(cfg)
        if args.steps is not None or args.seed is not None:
            raise SystemExit("Test subjects use the frozen step budget and seed")
    steps = args.steps if args.steps is not None else target_steps
    seed = args.seed if args.seed is not None else per_subject_seed(base_seed, subject)
    src_ckpt = source_checkpoint(cfg, source_steps, base_seed)
    if args.role != "scratch" and not src_ckpt.exists():
        raise SystemExit(f"source checkpoint missing: {src_ckpt}\nRun --role source first.")

    if args.role == "frozen":
        run_id = f"frozen_{subject}"
        if reuse_completed(run_id, cfg, args.force):
            return 0
        try:
            meta = frozen_inference(
                run_id=run_id, subject=subject, source_checkpoint=src_ckpt,
                device=device, cfg=cfg,
            )
        except (Exception, KeyboardInterrupt) as e:
            record_failure(run_id, "frozen", subject, e)
            raise
        print(f"frozen done: weights unchanged={meta['weights_unchanged']}")
        return 0

    init = src_ckpt if args.role == "adapted" else None
    run_id = f"{args.role}_{subject}_s{steps}_seed{seed}"
    if reuse_completed(run_id, cfg, args.force):
        return 0
    try:
        meta = train_self_supervised(
            run_id=run_id, subject=subject, init_checkpoint=init,
            max_steps=steps, seed=seed, device=device, cfg=cfg, role=args.role,
        )
    except (Exception, KeyboardInterrupt) as e:
        record_failure(run_id, args.role, subject, e)
        raise
    print(f"{args.role} done: best step {meta['best_step']}, val L1 {meta['best_val_l1']:.6f}, "
          f"{meta['train_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
