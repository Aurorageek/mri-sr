"""Verify that self-supervised training only ever reads the Sinc LR image.

Run with::

    python -m unittest discover -s empirical_study/tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.self_supervised_dataset as ssd  # noqa: E402
from empirical_study.scripts import rq1_common
from empirical_study.scripts.rq1_common import (  # noqa: E402
    LR_GLOB_SUFFIX, _make_datasets, assert_g_path, g_path_for, load_config, split_lists,
)


class TestNoHRLeakage(unittest.TestCase):
    def test_subject_roles_are_disjoint(self):
        cfg = load_config()
        roles = split_lists(cfg)
        self.assertEqual(len(roles["source"]), 1)
        self.assertEqual(len(roles["test"]), 8)
        cfg["_split"]["test"][0] = roles["source"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            split_lists(cfg)

    def test_training_dataset_requests_only_sinc_lr(self):
        subject = "IXI002-Guys-0828-T1"
        cfg = load_config()
        asked: list[str] = []
        real_load = ssd.load_mri

        def spy(path, **kwargs):
            asked.append(str(path))
            if not str(path).endswith(LR_GLOB_SUFFIX) or "_HR" in str(path):
                raise AssertionError(f"training touched non-RQ1 input: {path}")
            return real_load(path, **kwargs)

        with mock.patch.object(ssd, "load_mri", spy), mock.patch.object(rq1_common, "load_mri", spy):
            train_ds, val_ds, scale = _make_datasets(cfg, g_path_for(subject), seed=42)
            rq1_common.load_and_normalize_g(subject)
        self.assertTrue(asked, "dataset construction loaded nothing")
        self.assertTrue(all(a.endswith(LR_GLOB_SUFFIX) for a in asked))
        self.assertGreater(scale, 0)
        self.assertEqual(train_ds.filter_names, ["paper"])
        self.assertGreater(len(train_ds), 0)
        self.assertGreater(len(val_ds), 0)
        self.assertTrue(set(train_ds.r_indices).isdisjoint(val_ds.r_indices))
        self.assertTrue(all(index % 5 == 0 for index in val_ds.r_indices))

    def test_assert_g_path_rejects_hr(self):
        hr = PROJECT_ROOT / "data" / "processed" / "IXI002-Guys-0828-T1" / \
            "IXI002-Guys-0828-T1_HR.nii.gz"
        with self.assertRaises(ValueError):
            assert_g_path(hr)


if __name__ == "__main__":
    unittest.main()
