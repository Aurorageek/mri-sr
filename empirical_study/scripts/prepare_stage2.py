"""Prepare exact-stride r=4 inputs on the unchanged IXI reference grid."""

import argparse
import time

import nibabel as nib
import numpy as np

from empirical_study.scripts.rq1_common import (
    PROJECT_ROOT, STUDY_ROOT, g_path_for, hr_path_for, load_config, read_json,
    sha256_file, split_lists, write_json,
)
from src.dataset import load_mri
from src.degradation import degrade_through_plane, sinc_interpolate

R4_MANIFEST = STUDY_ROOT / "results" / "rq2_r4_acquisition.json"


def simulate_r4(data, affine, spacing):
    """Use a symmetric reflected working grid, integer decimation and native crop."""
    missing = (-data.shape[0]) % 4
    left = missing // 2
    right = missing - left
    padded = np.pad(data, ((left, right), (0, 0), (0, 0)), mode="reflect")
    work_affine = affine.copy()
    work_affine[:3, 3] -= left * affine[:3, 0]
    start = time.perf_counter()
    degraded = degrade_through_plane(
        padded, axis=0, r=4, spacing=spacing, affine=work_affine, filter_name="paper",
    )
    acquisition_seconds = time.perf_counter() - start
    start = time.perf_counter()
    g = sinc_interpolate(degraded.lr, axis=0, r=4, target_n=padded.shape[0])
    sinc_seconds = time.perf_counter() - start
    return g[left:left + data.shape[0]], degraded, (left, right), acquisition_seconds, sinc_seconds


def save_volume(data, affine, path):
    temp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), temp)
    temp.replace(path)


def prepare_subject(subject):
    source = hr_path_for(subject)
    output = g_path_for(subject, 4)
    coarse = output.parent / f"{subject}_lr_r4_paper.nii.gz"
    sidecar = output.parent / "acquisition.json"
    hr_hash = sha256_file(source)
    if sidecar.exists():
        meta = read_json(sidecar)
        if (meta["source_sha256"], meta["g_sha256"], meta["lr_sha256"]) != (
                hr_hash, sha256_file(output), sha256_file(coarse)):
            raise ValueError(f"r=4 acquisition hash mismatch: {subject}")
        return meta
    vol = load_mri(source, canonical=True)
    if nib.aff2axcodes(vol.affine) != ("R", "A", "S"):
        raise ValueError(f"Unexpected orientation for {subject}")
    g, degraded, padding, acquisition_seconds, sinc_seconds = simulate_r4(
        vol.data, vol.affine, vol.voxel_spacing,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_volume(degraded.lr, degraded.lr_affine, coarse)
    save_volume(g, vol.affine, output)
    meta = {
        "subject": subject, "r": 4, "axis": 0, "filter": "paper",
        "boundary": "symmetric_reflect_to_multiple",
        "padding_r": list(padding), "fft_length": degraded.hr_shape[0],
        "reference_shape": list(vol.data.shape), "lr_shape": list(degraded.lr.shape),
        "reference_spacing_mm": list(vol.voxel_spacing),
        "lr_spacing_mm": list(degraded.lr_spacing),
        "cutoff_cycles_mm": 1 / (8 * vol.voxel_spacing[0]),
        "source_hr": source.relative_to(PROJECT_ROOT).as_posix(),
        "source_sha256": hr_hash, "g_path": output.relative_to(PROJECT_ROOT).as_posix(),
        "g_sha256": sha256_file(output), "lr_path": coarse.relative_to(PROJECT_ROOT).as_posix(),
        "lr_sha256": sha256_file(coarse), "acquisition_seconds": acquisition_seconds,
        "sinc_seconds": sinc_seconds,
    }
    write_json(sidecar, meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+")
    args = parser.parse_args()
    roles = split_lists(load_config())
    cohort = roles["source"] + roles["development"] + roles["test"]
    subjects = args.subjects or cohort
    if not set(subjects) <= set(cohort):
        parser.error("A requested subject is outside the Stage 2 cohort.")
    manifest = read_json(R4_MANIFEST) if R4_MANIFEST.exists() else {"subjects": {}}
    for subject in subjects:
        meta = prepare_subject(subject)
        manifest["subjects"][subject] = meta
        write_json(R4_MANIFEST, manifest)
        print(f"{subject}: {meta['reference_shape'][0]} → {meta['fft_length']} → "
              f"{meta['lr_shape'][0]} → native reference grid", flush=True)


if __name__ == "__main__":
    main()
