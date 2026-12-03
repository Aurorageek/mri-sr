"""Shared implementation for the RQ1 empirical study.

Design rules enforced here
--------------------------
1. Training / adaptation / inference only ever open files whose name ends in
   ``_sinc_r2_paper.nii.gz`` (the Sinc interpolation of the simulated LR image).
   Any path that looks like an HR reference is rejected by :func:`assert_g_path`.
2. ``Frozen`` never updates parameters. The caller records a SHA-256 of the
   state dict before and after inference and compares them.
3. ``Scratch`` is initialised from a fresh, per-subject random seed. It never
   inherits weights from any other run.
4. ``Adapted`` always reloads the exact same source checkpoint. No run chains
   into another target subject.
5. Checkpoint selection uses only the internal self-supervised validation L1 on
   held-out R slices. HR is never touched during training.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_mri
from src.degradation import degrade_through_plane, sinc_interpolate
from src.edsr import EDSR, count_parameters
from src.self_supervised_dataset import SMOREDataset, _foreground_scale

STUDY_ROOT = PROJECT_ROOT / "empirical_study"
PROCESSED = PROJECT_ROOT / "data" / "empirical_study"
CONFIG_PATH = STUDY_ROOT / "configs" / "rq1.yaml"
SPLIT_PATH = STUDY_ROOT / "configs" / "subject_split.yaml"
FREEZE_PATH = STUDY_ROOT / "configs" / "rq1_frozen.json"

LR_GLOB_SUFFIX = "_sinc_r2_paper.nii.gz"


# ---------------------------------------------------------------------------
# Paths and leakage guards
# ---------------------------------------------------------------------------
def subject_dir(subject: str) -> Path:
    return PROCESSED / subject


def g_path_for(subject: str, scale: int = 2) -> Path:
    if scale == 2:
        return subject_dir(subject) / f"{subject}{LR_GLOB_SUFFIX}"
    if scale == 4:
        return PROCESSED / "stage2_r4" / subject / f"{subject}_sinc_r4_paper.nii.gz"
    raise ValueError(f"Unsupported study scale: {scale}")


def hr_path_for(subject: str) -> Path:
    return PROJECT_ROOT / "data" / "raw" / "ixi" / f"{subject}.nii.gz"


def project_path(path: str) -> Path:
    return PROJECT_ROOT / path.replace("\\", "/")


def assert_g_path(path: str | Path) -> Path:
    """Reject any training/inference input that is not the Sinc LR image.

    The check is deliberately strict: the basename must end with
    ``_sinc_r2_paper.nii.gz``. This blocks accidental use of ``*_HR.nii.gz``
    or of an old Gaussian/Box Sinc image.
    """
    p = Path(path)
    if not p.name.endswith((LR_GLOB_SUFFIX, "_sinc_r4_paper.nii.gz", "_sinc_psf.nii.gz")):
        raise ValueError(
            f"Refusing to use non-RQ1 input {p.name!r}; expected *{LR_GLOB_SUFFIX}"
        )
    if "_HR" in p.name:
        raise ValueError(f"HR reference path passed to training: {p}")
    return p


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def state_dict_sha256(state: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode("utf-8"))
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def model_sha256(model: torch.nn.Module) -> str:
    return state_dict_sha256(model.state_dict())


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def load_config() -> dict:
    import yaml

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    split = yaml.safe_load(SPLIT_PATH.read_text(encoding="utf-8"))
    cfg["_split"] = split
    data = cfg["data"]
    if (data["r"], data["through_plane_axis"], data["degradation"]) != (2.0, 0, "paper"):
        raise ValueError("RQ1 only supports r=2, canonical axis R, and Rect × Fermi")
    return cfg


def config_id(cfg: dict) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return "rq1_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def require_frozen(cfg: dict) -> dict:
    if not FREEZE_PATH.exists():
        raise ValueError("Complete development and run freeze_rq1 before formal testing")
    lock = read_json(FREEZE_PATH)
    if lock["config_id"] != config_id(cfg) or lock["test_subjects"] != split_lists(cfg)["test"]:
        raise ValueError("The current test configuration differs from the frozen protocol")
    return lock


def split_lists(cfg: dict) -> dict:
    s = cfg["_split"]
    roles = {
        "source": [s["source"][0]["id"]],
        "development": list(s["development"]),
        "test": list(s["test"]),
        "held_out": list(s["held_out_unused"]),
    }
    members = [subject for group in roles.values() for subject in group]
    if len(s["source"]) != 1 or len(members) != len(set(members)):
        raise ValueError("Expected one source and disjoint subject roles")
    return roles


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def per_subject_seed(base_seed: int, subject: str) -> int:
    """Deterministic, subject-specific seed for independent Scratch inits."""
    digest = hashlib.sha256(subject.encode("utf-8")).hexdigest()
    return int(base_seed) + int(digest[:8], 16) % 100000


# ---------------------------------------------------------------------------
# Data preparation: simulate the paper-aligned LR image
# ---------------------------------------------------------------------------
def prepare_lr(subject: str, r: float = 2.0, overwrite: bool = False) -> dict:
    """Simulate ``HR -> degrade_paper(axis=R) -> Sinc`` and save g.

    HR is read here (and only here outside evaluation) because it is the
    acquisition simulation source. The saved g is the *only* input any training
    component may read afterwards.
    """
    import nibabel as nib

    hr_path = hr_path_for(subject)
    out_path = g_path_for(subject)
    sidecar = out_path.parent / "acquisition.json"
    hr_hash = sha256_file(hr_path)
    if out_path.exists() and sidecar.exists() and not overwrite:
        meta = read_json(sidecar)
        if meta["source_sha256"] != hr_hash or meta["g_sha256"] != sha256_file(out_path):
            raise ValueError(f"Acquisition checksum mismatch for {subject}")
        return {**meta, "status": "verified"}

    hr_vol = load_mri(hr_path, canonical=True)
    hr = hr_vol.data.astype(np.float64)
    if nib.aff2axcodes(hr_vol.affine) != ("R", "A", "S") or hr.shape[0] % int(r):
        raise ValueError(f"{subject} requires a canonical grid divisible along R by {r:g}")
    start = time.perf_counter()
    deg = degrade_through_plane(
        hr, axis=0, r=r, spacing=hr_vol.voxel_spacing, affine=hr_vol.affine,
        filter_name="paper",
    )
    acquisition_seconds = time.perf_counter() - start
    start = time.perf_counter()
    g = sinc_interpolate(deg.lr, axis=0, r=r, target_n=hr.shape[0])
    sinc_seconds = time.perf_counter() - start
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / "prepared.tmp.nii.gz"
    nib.save(nib.Nifti1Image(g.astype(np.float32), hr_vol.affine), str(tmp))
    tmp.replace(out_path)

    meta = {
        "subject": subject,
        "source_hr": hr_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_sha256": hr_hash,
        "g_path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "g_sha256": sha256_file(out_path),
        "filter": "paper",
        "equation": "rect(r*u) * Fermi(u;r), Fermi=1/(1+exp((|u|-1/(2r))/(10/L)))",
        "r": r,
        "axis": 0,
        "axis_name": "R (canonical RAS+ axis 0)",
        "hr_shape": list(hr.shape),
        "lr_length_axis0": int(deg.lr.shape[0]),
        "lr_spacing_mm": list(deg.lr_spacing),
        "spacing_mm": [float(x) for x in hr_vol.voxel_spacing],
        "acquisition_seconds": acquisition_seconds,
        "sinc_seconds": sinc_seconds,
        "note": "g is the ONLY permitted training input; HR is for simulation/evaluation only",
    }
    write_json(sidecar, meta)
    return {**meta, "status": "created"}


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def build_model(cfg: dict, device: torch.device) -> EDSR:
    m = cfg["model"]
    options = dict(n_resblocks=int(m.get("n_resblocks", 8)), n_feats=int(m.get("n_feats", 64)),
                   res_scale=float(m.get("res_scale", 0.1)), n_channels=int(m.get("n_channels", 1)))
    if m.get("name") == "WDSR-B-inspired":
        from src.wdsr import build_wdsr

        return build_wdsr(**options, expansion=m["expansion"], bottleneck=m["bottleneck"]).to(device)
    return EDSR(**options).to(device)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[EDSR, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = ck.get("config", {}).get("model", {})
    model = build_model({"model": m}, device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


# ---------------------------------------------------------------------------
# Inference (single direction: R-A slices, deblur along R = slice axis 0)
# ---------------------------------------------------------------------------
@torch.no_grad()
def infer_volume(model: EDSR, g: np.ndarray, device: torch.device,
                 batch_size: int = 4) -> np.ndarray:
    model.eval()
    n_r, n_a, n_s = g.shape
    out = np.zeros_like(g, dtype=np.float32)
    for s0 in range(0, n_s, batch_size):
        s1 = min(s0 + batch_size, n_s)
        batch = np.concatenate(
            [g[:, :, s][None, None, ...] for s in range(s0, s1)], axis=0
        ).astype(np.float32)
        x = torch.from_numpy(batch).to(device)
        y = model(x).cpu().numpy()
        for k, s in enumerate(range(s0, s1)):
            out[:, :, s] = y[k, 0]
    return out


def load_and_normalize_g(subject: str, scale: int = 2, input_path: Path | None = None
                         ) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (raw g, scale, affine). Uses the LR image only."""
    p = assert_g_path(input_path if input_path is not None else g_path_for(subject, scale))
    vol = load_mri(p, canonical=True)
    g = vol.data.astype(np.float64)
    scale = _foreground_scale(g)
    return g, float(scale), vol.affine


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _make_datasets(cfg: dict, g_path: Path, seed: int, *, degrade_slice=None):
    t = cfg["training"]
    d = cfg["data"]
    g_path = assert_g_path(g_path)
    vol = load_mri(g_path, canonical=True)
    scale = _foreground_scale(vol.data.astype(np.float64))
    common = dict(
        r=float(d["r"]),
        filter_name=d["degradation"],
        patch_size=int(t["patch_size"]),
        patches_per_slice=int(t["patches_per_slice"]),
        val_interval=int(t["val_interval"]),
        seed=seed,
        scale=scale,
        noise_sigma=0.0,
        degrade_slice=degrade_slice,
    )
    train_ds = SMOREDataset(g_path, mode="train", **common)
    val_ds = SMOREDataset(g_path, mode="val", **common)
    return train_ds, val_ds, scale


def _plot_run_curves(log_dir: Path, run_id: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_rows = list(csv.DictReader((log_dir / "train.csv").open(encoding="utf-8")))
    val_rows = list(csv.DictReader((log_dir / "val.csv").open(encoding="utf-8")))
    if not train_rows or not val_rows:
        return
    tl = [float(r["train_l1"]) for r in train_rows]
    vs = [int(r["global_step"]) for r in val_rows]
    vl = [float(r["val_l1"]) for r in val_rows]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot([int(r["global_step"]) for r in train_rows], tl,
                 lw=1, color="#3b6ea5", label="Training L1")
    axes[0].set_xlabel("Global step")
    axes[0].set_ylabel("L1 loss")
    axes[0].set_title("Training loss")
    axes[1].plot(vs, vl, marker="o", ms=2, lw=1.2, color="#c0504d")
    axes[1].set_xlabel("Global step")
    axes[1].set_ylabel("Validation L1")
    axes[1].set_title("Self-supervised validation")
    fig.suptitle(run_id, fontsize=9)
    fig.tight_layout()
    fig.savefig(log_dir / "curves.png", dpi=300)
    plt.close(fig)


def atomic_torch_save(value, path: Path) -> None:
    temp = path.with_suffix(".pt.tmp")
    torch.save(value, temp)
    temp.replace(path)


def trim_csv(path: Path, step: int) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(row for row in rows if int(row[0]) <= step)
    temp.replace(path)


def train_self_supervised(
    *,
    run_id: str,
    subject: str,
    init_checkpoint: str | Path | None,
    max_steps: int,
    seed: int,
    device: torch.device,
    cfg: dict,
    role: str,
    auxiliary_loss=None,
    auxiliary_weight: float = 0.0,
    resumable: bool = False,
    input_path: Path | None = None,
    degrade_slice=None,
) -> dict:
    """Self-supervised training on the target/source g; never reads HR.

    ``init_checkpoint=None`` means random initialisation (source / scratch).
    ``init_checkpoint=path`` means fine-tuning from theta_A (adapted).
    """
    g_path = assert_g_path(input_path if input_path is not None else g_path_for(subject, int(cfg["data"]["r"])))
    splits = split_lists(cfg)
    if max_steps < 1 or role not in ("source", "adapted", "scratch"):
        raise ValueError("A valid training role and a positive step budget are required")
    if role == "source" and subject != splits["source"][0]:
        raise ValueError("Source training is restricted to the source subject")
    if role != "source" and subject not in splits["development"] + splits["test"]:
        raise ValueError("Target training is restricted to development and test subjects")
    if (init_checkpoint is not None) != (role == "adapted"):
        raise ValueError("Only Adapted may load a source checkpoint")
    set_determinism(seed)

    t = cfg["training"]
    ckpt_dir = STUDY_ROOT / "results" / "checkpoints" / run_id
    log_dir = STUDY_ROOT / "logs" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "run_id": run_id, "config_id": config_id(cfg), "subject": subject, "role": role,
        "seed": seed, "max_steps": max_steps, "g_sha256": sha256_file(g_path),
        "init_checkpoint_sha256": sha256_file(init_checkpoint) if init_checkpoint else None,
        "auxiliary_weight": auxiliary_weight,
    }
    resume_path = ckpt_dir / "resume.pt"
    previous = None
    if resumable and resume_path.exists():
        previous = torch.load(resume_path, map_location="cpu", weights_only=True)
        if previous["fingerprint"] != fingerprint:
            raise ValueError(f"Cannot resume with changed experiment inputs: {run_id}")
    write_json(log_dir / "meta_running.json", {
        "run_id": run_id, "role": role, "subject": subject, "status": "running",
        "seed": seed, "max_steps": max_steps, "g_path": str(g_path.relative_to(PROJECT_ROOT)),
        "init_checkpoint": str(Path(init_checkpoint).relative_to(PROJECT_ROOT)) if init_checkpoint else None,
        "config": {"data": cfg["data"], "model": cfg["model"], "training": cfg["training"]},
        "fingerprint": fingerprint,
    })

    data_options = {"degrade_slice": degrade_slice} if degrade_slice is not None else {}
    train_ds, val_ds, scale = _make_datasets(cfg, g_path, seed, **data_options)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=int(t["batch_size"]), shuffle=True,
        num_workers=int(t["num_workers"]), drop_last=True,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(seed),
    )
    # SMOREDataset draws a fresh crop each time. Hold these draws fixed across
    # all checkpoints and both initializations for a subject.
    fixed_val = [val_ds[i] for i in range(len(val_ds))]
    val_loader = torch.utils.data.DataLoader(
        fixed_val, batch_size=int(t["batch_size"]), shuffle=False,
        num_workers=int(t["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )
    steps_per_epoch = max(len(train_loader), 1)

    model = build_model(cfg, device)
    if init_checkpoint is not None:
        ck = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if ck["role"] != "source" or ck["subject"] != splits["source"][0]:
            raise ValueError("Adapted requires the designated source checkpoint")
        if any(ck["config"][k] != cfg[k] for k in ("data", "model")):
            raise ValueError("Source checkpoint acquisition or model configuration mismatch")
        model.load_state_dict(ck["model_state_dict"])
        init_sha = state_dict_sha256(model.state_dict())
        init_step = int(ck.get("step", -1))
    else:
        init_sha = state_dict_sha256(model.state_dict())
        init_step = -1

    opt = torch.optim.Adam(
        model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"])
    )

    from torch.utils.tensorboard import SummaryWriter
    start_step = previous["step"] if previous else 0
    train_path, val_path = log_dir / "train.csv", log_dir / "val.csv"
    mode = "a" if previous else "w"
    if previous:
        for path in (train_path, val_path):
            trim_csv(path, start_step)
        model.load_state_dict(previous["model"])
        opt.load_state_dict(previous["optimizer"])
        best_ckpt = ckpt_dir / "best.pt"
        if not best_ckpt.exists() or sha256_file(best_ckpt) != previous["best_sha256"]:
            atomic_torch_save(previous["best_checkpoint"], best_ckpt)
        print(f"Resuming {run_id} from step {start_step}", flush=True)
    with (
        SummaryWriter(log_dir=str(log_dir / "tensorboard"),
                      purge_step=start_step + 1 if previous else None) as writer,
        train_path.open(mode, newline="", encoding="utf-8") as train_f,
        val_path.open(mode, newline="", encoding="utf-8") as val_f,
    ):
        tw = csv.writer(train_f); vw = csv.writer(val_f)
        if not previous:
            train_header = ["global_step", "epoch", "wall_time_s", "train_l1", "learning_rate", "gpu_mem_mb"]
            if resumable:
                train_header += ["aux_loss", "weighted_aux_loss", "total_loss"]
            tw.writerow(train_header)
            vw.writerow(["global_step", "epoch", "wall_time_s", "val_l1", "best_val_l1", "best_step", "gpu_mem_mb"])

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        best_val = float("inf"); best_step = 0
        best_checkpoint = None

        def training_batches():
            while True:
                yield from train_loader

        if not len(train_loader):
            raise ValueError("No complete training batches")
        train_iter = training_batches()
        saved_elapsed = saved_peak = 0.0
        if previous:
            for _ in range(start_step):
                next(train_iter)
            best_val, best_step = previous["best_val"], previous["best_step"]
            best_checkpoint = previous["best_checkpoint"]
            saved_elapsed, saved_peak = previous["elapsed"], previous["peak_mb"]
            initial_val, vl = previous["initial_val"], previous["val"]
        t0 = time.perf_counter() - saved_elapsed

        def peak_mb():
            current = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0
            return max(saved_peak, current)

        @torch.inference_mode()
        def validate():
            model.eval()
            total = 0.0
            for xv, yv in val_loader:
                xv, yv = xv.to(device), yv.to(device)
                total += F.l1_loss(model(xv), yv).item() * xv.size(0)
            value = total / len(fixed_val)
            if not np.isfinite(value):
                raise RuntimeError("Non-finite self-supervised validation loss")
            return value

        if not previous:
            initial_val = validate()
            vw.writerow([0, 0, round(time.perf_counter() - t0, 3), round(initial_val, 8), "", "", ""])
            val_f.flush()
            writer.add_scalar("val/l1", initial_val, 0)

        for step in range(start_step + 1, max_steps + 1):
            x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            model.train()
            opt.zero_grad()
            out = model(x)
            spatial = F.l1_loss(out, y)
            auxiliary = auxiliary_loss(out, y) if auxiliary_loss is not None else None
            loss = spatial + auxiliary_weight * auxiliary if auxiliary is not None and auxiliary_weight else spatial
            loss.backward()
            opt.step()

            if step == 1 or step % int(t["log_interval"]) == 0 or step == max_steps:
                loss_value = loss.item()
                if not np.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite self-supervised training loss at step {step}")
                wall = time.perf_counter() - t0
                spatial_value = spatial.item()
                record = [step, round(step / steps_per_epoch, 4), round(wall, 3),
                          spatial_value, opt.param_groups[0]["lr"], round(peak_mb(), 1)]
                if resumable:
                    aux_value = auxiliary.item() if auxiliary is not None else 0.0
                    record += [aux_value, auxiliary_weight * aux_value, loss_value]
                    writer.add_scalar("train/aux_loss", aux_value, step)
                    writer.add_scalar("train/weighted_aux_loss", auxiliary_weight * aux_value, step)
                    writer.add_scalar("train/total_loss", loss_value, step)
                tw.writerow(record)
                train_f.flush()
                writer.add_scalar("train/l1", spatial_value, step)
                writer.add_scalar("train/learning_rate", opt.param_groups[0]["lr"], step)
                writer.add_scalar("train/wall_time_s", wall, step)

            if step % int(t["val_every"]) == 0 or step == max_steps:
                vl = validate()
                if vl < best_val:
                    best_val = vl; best_step = step
                    selected = {
                        "step": step, "model_state_dict": model.state_dict(),
                        "val_l1": vl, "scale": scale, "role": role,
                        "subject": subject, "run_id": run_id, "config": cfg,
                    }
                    atomic_torch_save(selected, ckpt_dir / "best.pt")
                    if resumable:
                        best_checkpoint = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
                wall = time.perf_counter() - t0
                gpu_mb = peak_mb()
                vw.writerow([step, round(step / steps_per_epoch, 4), round(wall, 3),
                             round(vl, 8), round(best_val, 8), best_step, round(gpu_mb, 1)])
                val_f.flush()
                writer.add_scalar("val/l1", vl, step)
                writer.add_scalar("val/best_l1", best_val, step)
                if resumable:
                    writer.flush()
                    atomic_torch_save({
                        "fingerprint": fingerprint, "step": step, "model": model.state_dict(),
                        "optimizer": opt.state_dict(), "best_val": best_val, "best_step": best_step,
                        "initial_val": initial_val, "val": vl, "elapsed": time.perf_counter() - t0,
                        "peak_mb": gpu_mb, "best_checkpoint": best_checkpoint,
                        "best_sha256": sha256_file(ckpt_dir / "best.pt"),
                    }, resume_path)

        elapsed = time.perf_counter() - t0
        peak_mem = peak_mb()

        torch.save({
            "step": max_steps, "model_state_dict": model.state_dict(),
            "scale": scale, "role": role, "subject": subject,
            "run_id": run_id, "config": cfg,
        }, ckpt_dir / "last.pt")

    _plot_run_curves(log_dir, run_id)

    meta = {
        "run_id": run_id,
        "role": role,
        "subject": subject,
        "g_path": g_path.relative_to(PROJECT_ROOT).as_posix(),
        "g_sha256": sha256_file(g_path),
        "init_checkpoint": Path(init_checkpoint).relative_to(PROJECT_ROOT).as_posix() if init_checkpoint else None,
        "init_checkpoint_sha256": sha256_file(init_checkpoint) if init_checkpoint else None,
        "init_weights_sha256": init_sha,
        "init_step": init_step,
        "final_weights_sha256": model_sha256(model),
        "seed": seed,
        "max_steps": max_steps,
        "best_step": best_step,
        "best_val_l1": best_val,
        "initial_val_l1": initial_val,
        "last_val_l1": vl,
        "scale": scale,
        "n_train_slices": len(train_ds.r_indices),
        "n_val_slices": len(val_ds.r_indices),
        "n_params": count_parameters(model),
        "train_seconds": round(elapsed, 2),
        "peak_gpu_mb": round(peak_mem, 1),
        "checkpoint_best": (ckpt_dir / "best.pt").relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_last": (ckpt_dir / "last.pt").relative_to(PROJECT_ROOT).as_posix(),
        "log_dir": log_dir.relative_to(PROJECT_ROOT).as_posix(),
        "status": "completed",
        "config_id": config_id(cfg),
        "config": {
            "data": cfg["data"], "model": cfg["model"],
            "training": {k: v for k, v in cfg["training"].items()},
        },
    }
    if meta["init_weights_sha256"] == meta["final_weights_sha256"]:
        raise RuntimeError("Parameters did not change during training")
    meta["checkpoint_best_sha256"] = sha256_file(ckpt_dir / "best.pt")
    write_json(log_dir / "meta.json", meta)
    (log_dir / "meta_running.json").unlink(missing_ok=True)
    return meta


def reconstruction_path(subject: str, method: str, run_id: str) -> Path:
    return STUDY_ROOT / "results" / "reconstructions" / subject / f"{method}_{run_id}.nii.gz"


def measured_inference(*, run_id: str, method: str, subject: str, checkpoint: Path,
                       device: torch.device, cfg: dict, checkpoint_role: str | None = None,
                       input_path: Path | None = None) -> dict:
    """Reconstruct from g alone and record the exact checkpoint and weights."""
    import nibabel as nib

    scale_factor = int(cfg["data"]["r"])
    g_path = assert_g_path(input_path if input_path is not None else g_path_for(subject, scale_factor))
    model, ck = load_checkpoint(checkpoint, device)
    if method == "frozen":
        if ck["role"] != "source" or ck["subject"] != split_lists(cfg)["source"][0]:
            raise ValueError("Frozen requires the designated source checkpoint")
        model.requires_grad_(False)
    elif ck["role"] != (checkpoint_role or method) or ck["subject"] != subject:
        raise ValueError(f"Checkpoint does not belong to {method}/{subject}")
    if any(ck["config"][key] != cfg[key] for key in ("data", "model")):
        raise ValueError(f"Checkpoint configuration mismatch for {method}/{subject}")
    before = model_sha256(model)
    if before != state_dict_sha256(ck["model_state_dict"]):
        raise RuntimeError("Loaded weights differ from checkpoint weights")
    g, scale, affine = load_and_normalize_g(subject, scale_factor, input_path=input_path)
    g_norm = (g / scale).astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    rec_norm = infer_volume(model, g_norm, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1024 ** 2) if device.type == "cuda" else 0.0
    after = model_sha256(model)
    if before != after or not np.isfinite(rec_norm).all():
        raise RuntimeError(f"Inference modified weights or returned invalid intensities for {method}/{subject}")
    out = reconstruction_path(subject, method, run_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image((rec_norm * scale).astype(np.float32), affine), str(tmp))
    tmp.replace(out)
    meta = {
        "run_id": run_id, "role": method, "subject": subject,
        "g_path": g_path.relative_to(PROJECT_ROOT).as_posix(),
        "g_sha256": sha256_file(g_path),
        "checkpoint_best": checkpoint.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_best_sha256": sha256_file(checkpoint),
        "checkpoint_step": ck["step"],
        "weights_sha256_before": before,
        "weights_sha256_after": after,
        "weights_unchanged": True,
        "scale": scale,
        "inference_seconds": round(elapsed, 3),
        "peak_gpu_mb": round(peak_mb, 1),
        "n_params": count_parameters(model),
        "reconstruction": out.relative_to(PROJECT_ROOT).as_posix(),
        "reconstruction_sha256": sha256_file(out),
        "status": "completed",
        "config_id": config_id(cfg),
    }
    log_dir = STUDY_ROOT / "logs" / run_id
    write_json(log_dir / ("meta.json" if method == "frozen" else "inference.json"), meta)
    return meta


def frozen_inference(*, run_id: str, subject: str, source_checkpoint: Path,
                     device: torch.device, cfg: dict) -> dict:
    return measured_inference(run_id=run_id, method="frozen", subject=subject,
                              checkpoint=source_checkpoint, device=device, cfg=cfg)


def record_failure(run_id: str, role: str, subject: str, exc: BaseException) -> None:
    """Persist a failed run instead of silently losing it."""
    log_dir = STUDY_ROOT / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    write_json(log_dir / f"failure_{attempt}.json", {
        "run_id": run_id, "attempt_id": f"{run_id}_{attempt}",
        "role": role, "subject": subject, "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
    })


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "STUDY_ROOT", "PROJECT_ROOT", "PROCESSED", "LR_GLOB_SUFFIX",
    "load_config", "config_id", "split_lists", "subject_dir", "g_path_for", "hr_path_for",
    "assert_g_path", "sha256_file", "state_dict_sha256", "model_sha256",
    "set_determinism", "per_subject_seed", "prepare_lr",
    "build_model", "load_checkpoint", "infer_volume",
    "load_and_normalize_g",
    "train_self_supervised", "frozen_inference", "record_failure",
    "write_json", "read_json",
]
