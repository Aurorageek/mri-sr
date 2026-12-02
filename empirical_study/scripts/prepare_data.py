"""Generate the RQ1 LR inputs (paper-aligned degradation + Sinc) for all subjects.

Run once before any training. HR is read here only to simulate acquisition;
the resulting g is the sole training input for every learned method.

Usage::

    python empirical_study/scripts/prepare_data.py
    python empirical_study/scripts/prepare_data.py --subjects IXI002-Guys-0828-T1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from empirical_study.scripts.rq1_common import (  # noqa: E402
    STUDY_ROOT, load_config, prepare_lr, read_json, split_lists, write_json,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Prepare RQ1 paper-aligned LR images")
    p.add_argument("--subjects", nargs="*", default=None,
                   help="subset; default = all subjects in the frozen split")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    lists = split_lists(cfg)
    subjects = args.subjects or (lists["source"] + lists["development"] + lists["test"])
    r = float(cfg["data"]["r"])

    out = STUDY_ROOT / "results" / "lr_manifest.json"
    manifest = {}
    if args.subjects and out.exists():
        manifest = read_json(out)["subjects"]
    for s in subjects:
        info = prepare_lr(s, r=r, overwrite=args.overwrite)
        manifest[s] = info
        print(f"{info['status']:>8}  {s}  ->  {info['g_path']}")

    write_json(out, {
        "filter": "paper",
        "equation": "rect(r*u)*Fermi(u;r)",
        "r": r,
        "axis": 0,
        "subjects": manifest,
    })
    print(f"\nManifest: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
