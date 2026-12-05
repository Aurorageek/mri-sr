"""Select and freeze a stratified IXI-T1 replication cohort without model results."""

import argparse
import hashlib
import random
import re
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import write_csv
from src.metrics import brain_mask

BASELINE = "484bb723803166364942b0f922d9a004dbbee10c"
SEED = 20261203
CENTERS = ("HH", "Guys", "IOP")
ARCHIVE_BYTES = 4840816640
NAME = re.compile(r"(IXI\d{3})-([A-Za-z]+)-\d+-T1\.nii\.gz")
LOCAL = rq.PROJECT_ROOT / "data" / "stage4"
RESULTS = rq.STUDY_ROOT / "results"
SPLIT = LOCAL / "cohort.json"
MANIFEST = RESULTS / "stage4_subject_manifest.csv"


def history_ids():
    # Earlier results, docs, configuration and commit patches can mention runs
    # whose artifacts are absent from the current tree.
    command = ["git", "log", "--all", "-p", "--no-ext-diff", "--",
               "*.md", "*.yaml", "*.json", "*.csv", "*.py"]
    patches = subprocess.check_output(command, cwd=rq.PROJECT_ROOT)
    ids = {x.decode("ascii") for x in re.findall(rb"IXI\d{3}", patches)}
    for area in ("data/processed", "data/empirical_study", "data/raw/ixi", "results",
                 "empirical_study/logs", "empirical_study/results/checkpoints"):
        for path in (rq.PROJECT_ROOT / area).iterdir():
            ids.update(re.findall(r"IXI\d{3}", path.name))
    return ids


def quality(path):
    image = nib.load(path)
    spacing = tuple(map(float, image.header.get_zooms()))
    if len(image.shape) != 3 or min(image.shape) < 32 or (
        not np.isfinite(spacing).all() or min(spacing) <= 0
        or not np.isfinite(image.affine).all()
        or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8
        or image.header.get_xyzt_units()[0] not in ("mm", "unknown")
    ):
        raise ValueError("invalid 3D header, spacing or affine")
    canonical = nib.as_closest_canonical(image)
    if nib.aff2axcodes(canonical.affine) != ("R", "A", "S") or canonical.shape[0] % 2:
        raise ValueError("canonical R grid must be even for the frozen r=2 protocol")
    voxels = canonical.get_fdata(dtype=np.float32)
    if not np.isfinite(voxels).all() or not np.ptp(voxels) > 0:
        raise ValueError("non-finite or constant volume")
    mask = brain_mask(voxels)
    if mask.sum() < 1000 or np.ptp(voxels[mask]) <= 0:
        raise ValueError("insufficient valid reference foreground")
    return {"original_shape": "x".join(map(str, image.shape)),
            "spacing_mm": "x".join(f"{x:.8g}" for x in spacing),
            "orientation": "".join(nib.aff2axcodes(image.affine)),
            "affine_sha256": hashlib.sha256(image.affine.astype("<f8").tobytes()).hexdigest()}


def select(archive_path):
    if SPLIT.exists():
        raise FileExistsError(f"Existing frozen cohort at {SPLIT}")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Expected the complete 4,840,816,640-byte IXI-T1 archive")
    roles = rq.split_lists(rq.load_config())
    excluded = history_ids()
    for name in roles["source"] + roles["development"] + roles["test"]:
        if name.split("-")[0] not in excluded:
            raise ValueError(f"Historical role was absent from audit: {name}")
    records, subjects, by_center = [], {}, {center: [] for center in CENTERS}
    with tarfile.open(archive_path, "r:") as archive:
        indexed = {}
        for member in archive.getmembers():
            name = Path(member.name).name
            match = NAME.fullmatch(name)
            if member.isfile() and match:
                indexed.setdefault(match[1], []).append((member, match[2], name))
        # Cross-check the mirror's overlapping public originals byte for byte.
        checked = {}
        for path in sorted(rq.hr_path_for(roles["source"][0]).parent.glob("*.nii.gz")):
            datum = next((m for m, _, n in indexed.get(path.name.split("-")[0], []) if n == path.name), None)
            if datum is None:
                raise ValueError(f"Local official file absent from the archive: {path.name}")
            digest = hashlib.sha256(archive.extractfile(datum).read()).hexdigest()
            if digest != rq.sha256_file(path):
                raise ValueError(f"Official overlap checksum mismatch: {path.name}")
            checked[path.name] = digest
        for public_id, entries in sorted(indexed.items()):
            if public_id not in excluded and len(entries) == 1 and entries[0][1] in CENTERS:
                by_center[entries[0][1]].append(public_id)
        rng = random.Random(SEED)
        for center in CENTERS:
            rng.shuffle(by_center[center])

        def add(alias, name, cohort, center, rank, status, digest="", header=None, reason=""):
            records.append({
                "subject_id": alias, "center": center, "cohort": cohort, "selection_rank": rank,
                "original_shape": "", "spacing_mm": "", "orientation": "", "affine_sha256": "",
                **(header or {}), "sha256": digest, "qc_status": status, "reason": reason,
            })
            subjects[alias] = name

        for cohort, names, prefix in (("original", roles["test"], "O"),
                                     ("source", roles["source"], "A"),
                                     ("development", roles["development"], "D")):
            for rank, name in enumerate(names, 1):
                path = rq.hr_path_for(name)
                add("A" if prefix == "A" else f"{prefix}{rank:02d}", name, cohort,
                    name.split("-")[1], rank, "pass", checked[path.name], quality(path))

        count, accepted, consumed = Counter(), [], set()

        def next_valid(center, alias, cohort):
            for rank, public_id in enumerate(by_center[center], 1):
                if public_id in consumed:
                    continue
                consumed.add(public_id)
                member, _, filename = indexed[public_id][0]
                path = rq.hr_path_for(filename.removesuffix(".nii.gz"))
                payload = archive.extractfile(member).read()
                temp = LOCAL / filename
                temp.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                try:
                    header = quality(temp)
                except (OSError, ValueError, nib.filebasedimages.ImageFileError, EOFError) as exc:
                    add(f"{center}-excluded-{rank:03d}", filename.removesuffix(".nii.gz"),
                        "excluded", center, rank, "fail", digest, reason=str(exc).replace(str(LOCAL), "<QC>"))
                    continue
                if digest in checked.values() or any(row["sha256"] == digest for row in records):
                    add(f"{center}-excluded-{rank:03d}", filename.removesuffix(".nii.gz"),
                        "excluded", center, rank, "fail", digest, header, "duplicate SHA-256")
                    continue
                temp.replace(path)
                add(alias, filename.removesuffix(".nii.gz"), cohort, center, rank, "pass", digest, header)
                return True
            return False

        for center in CENTERS:
            for _ in range(8):
                alias = f"N{len(accepted) + 1:02d}"
                if not next_valid(center, alias, "new"):
                    break
                accepted.append(alias)
                count[center] += 1
        while len(accepted) < 24:
            alias = f"N{len(accepted) + 1:02d}"
            for center in sorted(CENTERS, key=lambda c: (count[c], CENTERS.index(c))):
                if next_valid(center, alias, "new"):
                    accepted.append(alias)
                    count[center] += 1
                    break
            else:
                raise ValueError("Fewer than 24 QC-passing independent subjects")

        sources = ["A"]
        for alias, preferred in (("B", "HH"), ("C", "IOP")):
            if not any(next_valid(center, alias, "source") for center in
                       (preferred, *(c for c in CENTERS if c != preferred))):
                raise ValueError(f"No QC-passing supplemental source {alias}")
            sources.append(alias)
        targets = []
        rng = random.Random(SEED + 1)
        for center in CENTERS:
            pool = [row["subject_id"] for row in records if row["cohort"] == "new" and row["center"] == center]
            targets.extend(rng.sample(pool, min(4, len(pool))))
        targets.extend(rng.sample([alias for alias in accepted if alias not in targets], 12 - len(targets)))
    for row in records:
        row["source_sensitivity_target"] = row["subject_id"] in targets
    write_csv(MANIFEST, records)
    if len({subjects[alias].split("-")[0] for alias in accepted + sources}) != 27:
        raise ValueError("Pseudonym/source overlap")
    rq.write_json(SPLIT, {
        "historical_subject_ids_excluded": sorted(excluded), "subjects": subjects,
        "eligible_order_by_center": by_center, "archive_files_by_subject": {
            key: [name for _, _, name in entries] for key, entries in indexed.items()},
        "official_overlap_sha256": checked, "seed": SEED, "new": accepted,
        "sources": sources, "source_targets": sorted(targets), "center_counts": dict(count),
        "manifest_sha256": rq.sha256_file(MANIFEST),
    })
    print(f"Frozen validation counts: {dict(count)}; checked {len(checked)} official files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=LOCAL / "IXI-T1-monai.tar")
    select(parser.parse_args().archive)


if __name__ == "__main__":
    main()
