"""Select frequency-loss weights on development LR, then run RQ3 r=2."""

import argparse
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn.functional import l1_loss

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import write_csv
from empirical_study.scripts.frequency_losses import LOSSES
from empirical_study.scripts.stage2_common import (
    LOGS, RESULTS, evaluate, export, fit, gpu, history, infer, rq1_source, stage_config,
)

LOCK = rq.STUDY_ROOT / "configs" / "rq3_frozen.json"
PAIRS = [("wavelet", "adapted"), ("fourier", "adapted"), ("wavelet", "fourier")]


def scale_probe(subject, cfg, device, source, spec):
    model, _ = rq.load_checkpoint(rq.project_path(source["checkpoint_best"]), device)
    seed = rq.per_subject_seed(cfg["training"]["seed"], subject)
    train, _, _ = rq._make_datasets(cfg, rq.g_path_for(subject), seed)
    loader = torch.utils.data.DataLoader(
        train, batch_size=cfg["training"]["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    measurements = []
    for i, (x, y) in enumerate(loader):
        if i == 8:
            break
        y = y.to(device)
        with torch.no_grad():
            out = model(x.to(device))
        out.requires_grad_()
        spatial = l1_loss(out, y)
        spatial_grad = torch.autograd.grad(spatial, out)[0].norm().item()
        for name, loss in LOSSES.items():
            value = loss(out, y)
            norm = torch.autograd.grad(value, out)[0].norm().item()
            for weight in spec["weight_candidates"][name]:
                measurements.append({
                    "subject_id": subject, "batch": i, "method": name, "weight": weight,
                    "spatial_l1": spatial.item(), "aux_loss": value.item(),
                    "spatial_grad_l2": spatial_grad, "aux_grad_l2": norm,
                    "weighted_to_spatial_loss": weight * value.item() / max(spatial.item(), 1e-12),
                    "weighted_to_spatial_grad": weight * norm / max(spatial_grad, 1e-12),
                })
    return measurements


def run(pilot_only=False):
    cfg, spec = stage_config("rq3")
    roles = rq.split_lists(cfg)
    pilots = spec["pilot_subjects"]
    if not pilots or not set(pilots) <= set(roles["development"]):
        raise ValueError("RQ3 tuning is restricted to development subjects")
    device = gpu()
    source = rq1_source(cfg)
    planned = {"config_id": rq.config_id(cfg), "scale": spec["scale"],
               "source_checkpoint_sha256": source["checkpoint_best_sha256"],
               "test_subjects": roles["test"], "pilot_subjects": pilots,
               "selection_rule": spec["selection"]}
    if LOCK.exists():
        lock = rq.read_json(LOCK)
        if not all(lock.get(key) == value for key, value in planned.items()):
            raise ValueError("RQ3 inputs differ from the frozen protocol")
    else:
        probe = [row for subject in pilots for row in scale_probe(subject, cfg, device, source, spec)]
        write_csv(RESULTS / "RQ3_development_loss_scale.csv", probe)
        candidates, weights = [], {}
        for method in LOSSES:
            ranking = []
            for weight in spec["weight_candidates"][method]:
                measured = []
                for subject in pilots:
                    meta = fit("rq3", method, subject, cfg, device, source, weight)
                    measured.append(meta["best_val_l1"])
                    candidates.append({
                        "method": method, "weight": weight, "subject_id": subject,
                        "best_spatial_val_l1": meta["best_val_l1"], "best_step": meta["best_step"],
                        "train_seconds": meta["train_seconds"], "run_id": meta["run_id"],
                    })
                ranking.append((np.mean(measured), weight))
            weights[method] = min(ranking)[1]
        pilot_csv = RESULTS / "RQ3_development_weights.csv"
        write_csv(pilot_csv, candidates)
        lock = {**planned, "weights": weights, "pilot_results_sha256": rq.sha256_file(pilot_csv),
                "frozen_utc": datetime.now(timezone.utc).isoformat()}
        rq.write_json(LOCK, lock)
        print(f"RQ3 frozen weights: {weights}", flush=True)
    if pilot_only:
        return

    baseline = {row["subject_id"]: row for row in history() if row["method"] == "adapted"}
    fits = {}
    for subject in roles["test"]:
        fits[subject] = {m: fit("rq3", m, subject, cfg, device, source, lock["weights"][m]) for m in LOSSES}
        expected = baseline[subject]
        if any(meta["init_weights_sha256"] != expected["initial_weights_sha256"]
               or meta["seed"] != int(expected["seed"])
               or meta["max_steps"] != int(expected["target_training_steps"])
               for meta in fits[subject].values()):
            raise ValueError(f"RQ3 baseline training lineage differs for {subject}")
    rows = []
    for subject in roles["test"]:
        print(f"[evaluate frequency losses] {subject}", flush=True)
        path = LOGS / "stage2_evaluations" / f"rq3_r2_test_{subject}.json"
        recon = {m: infer("rq3", m, subject, cfg, device, source, meta)
                 for m, meta in fits[subject].items()}
        fingerprint = {"config_id": rq.config_id(cfg),
                       "reconstructions": {m: meta["reconstruction_sha256"] for m, meta in recon.items()}}
        if path.exists():
            saved = rq.read_json(path)
            if saved["fingerprint"] != fingerprint:
                raise ValueError(f"Cached RQ3 evaluation inputs differ: {subject}")
            measured = saved["rows"]
        else:
            try:
                measured = evaluate("rq3", subject, cfg, recon, fits[subject], source)
            except (Exception, KeyboardInterrupt) as exc:
                rq.record_failure(f"rq3_eval_{subject}", "evaluation", subject, exc)
                raise
            rq.write_json(path, {"fingerprint": fingerprint, "rows": measured})
        rows.extend([baseline[subject], *measured])
    export("RQ3", rows, PAIRS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true")
    run(parser.parse_args().pilot_only)


if __name__ == "__main__":
    main()
