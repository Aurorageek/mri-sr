"""Create one checksummed observed LR and Sinc input per Stage 3 condition."""

import argparse
import time

import nibabel as nib
import numpy as np
import yaml

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.prepare_stage2 import save_volume
from src.acquisition import SliceGrid, sampled_fwhm_mm
from src.dataset import load_mri

CONFIG = rq.STUDY_ROOT / "configs" / "stage3.yaml"
MANIFEST = rq.STUDY_ROOT / "results" / "stage3_acquisition.json"


def spec():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def lr_path(subject, condition):
    if condition not in spec()["conditions"]:
        raise ValueError(f"Unknown Stage 3 acquisition condition: {condition}")
    return rq.PROCESSED / "stage3" / condition / subject / f"{subject}_sinc_psf.nii.gz"


def acq_config(contract, condition):
    return {**contract["acquisition"], "spacing_factor": contract["spacing_factor"],
            "thickness_ratio": contract["conditions"][condition]}


def prepare_subject(subject, conditions, contract):
    source = rq.hr_path_for(subject)
    hr_hash = rq.sha256_file(source)
    vol = None
    prepared = {}
    for condition in conditions:
        output = lr_path(subject, condition)
        coarse_path = output.with_name(f"{subject}_lr_psf.nii.gz")
        sidecar = output.parent / "acquisition.json"
        recipe = acq_config(contract, condition)
        if sidecar.exists():
            meta = rq.read_json(sidecar)
            if (meta["source_sha256"], meta["g_sha256"], meta["lr_sha256"], meta["acquisition"]) != (
                    hr_hash, rq.sha256_file(output), rq.sha256_file(coarse_path), recipe):
                raise ValueError(f"Acquisition cache mismatch: {condition}/{subject}")
            prepared[condition] = meta
            continue
        if vol is None:
            vol = load_mri(source, canonical=True)
            if nib.aff2axcodes(vol.affine) != ("R", "A", "S"):
                raise ValueError(f"Unexpected reference orientation for {subject}")
        pitch = vol.voxel_spacing[0]
        spacing = pitch * recipe["spacing_factor"]
        thickness = spacing * recipe["thickness_ratio"]
        grid = SliceGrid(vol.data.shape[0], pitch, thickness, spacing)
        start = time.perf_counter()
        coarse = grid.acquire(vol.data)
        acquisition_seconds = time.perf_counter() - start
        start = time.perf_counter()
        sinc = grid.interpolate(coarse)
        sinc_seconds = time.perf_counter() - start
        output.parent.mkdir(parents=True, exist_ok=True)
        save_volume(coarse, grid.affine(vol.affine), coarse_path)
        save_volume(sinc, vol.affine, output)
        meta = {
            "subject_id": subject, "condition": condition, "acquisition": recipe, "axis": 0,
            "source_sha256": hr_hash, "g_sha256": rq.sha256_file(output),
            "lr_sha256": rq.sha256_file(coarse_path),
            "g_path": output.relative_to(rq.PROJECT_ROOT).as_posix(),
            "lr_path": coarse_path.relative_to(rq.PROJECT_ROOT).as_posix(),
            "reference_shape": list(vol.data.shape), "lr_shape": list(coarse.shape),
            "reference_spacing_mm": list(vol.voxel_spacing),
            "lr_spacing_mm": [spacing, *vol.voxel_spacing[1:]],
            "thickness_mm": thickness, "gap_mm": spacing - thickness,
            "sampled_fwhm_mm": sampled_fwhm_mm(grid.profile, pitch),
            "sample_centers_native_voxels": grid.positions.tolist(),
            "psf_samples": grid.profile.tolist(),
            "reference_fov_r_mm": vol.data.shape[0] * pitch,
            "coarse_fov_r_mm": coarse.shape[0] * spacing,
            "observation_nyquist_cycles_mm": 1 / (2 * spacing),
            "reference_affine": vol.affine.tolist(), "coarse_affine": grid.affine(vol.affine).tolist(),
            "acquisition_seconds": acquisition_seconds, "sinc_seconds": sinc_seconds,
        }
        rq.write_json(sidecar, meta)
        prepared[condition] = meta
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+")
    args = parser.parse_args()
    contract = spec()
    roles = rq.split_lists(rq.load_config())
    available = roles["development"] + roles["test"]
    subjects = args.subjects or contract["pilot_subjects"] + roles["test"]
    if not set(subjects) <= set(available):
        parser.error("Subject outside the Stage 3 development or test split")
    out = rq.read_json(MANIFEST) if MANIFEST.exists() else {"subjects": {}}
    for subject in subjects:
        out["subjects"][subject] = prepare_subject(subject, contract["conditions"], contract)
        rq.write_json(MANIFEST, out)
        print(f"[prepare] {subject} · both acquisition conditions", flush=True)


if __name__ == "__main__":
    main()
