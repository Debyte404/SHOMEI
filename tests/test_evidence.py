import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.verify_paired_results import DEFAULT_FOLDERS, checked_passes, paired_changes
from scripts.verify_external_baseline import check_pass as check_external
from scripts.verify_open3d_calibration import (EXPECTED as EXPECTED_CAPS, FOLDERS, load_folder,
                                               pooled as pooled_calibration, recommendation)
from scripts.verify_unseen_scenes import check_pass as check_unseen
from shomei.failure_audit import _check_protocol, _trial_groups


class EvidenceTests(unittest.TestCase):
    def test_published_counts_and_paired_gains(self):
        passes, pools = checked_passes(DEFAULT_FOLDERS)
        method = "native_shortlist_refit_large"
        self.assertEqual(sum(width < 768 for width, _ in pools.values()), 4)
        self.assertEqual(sum(row[0] for p in passes for row in p["mutual"].values()), 3073)
        self.assertEqual(sum(row[0] for p in passes for row in p[method].values()), 3884)
        self.assertEqual(sum(row[1] > 2.9 for p in passes for row in p[method].values()), 1)
        self.assertEqual(tuple(map(sum, zip(*(paired_changes(p, method) for p in passes)))), (1022, 211))

    def test_copy_of_a_pass_cannot_count_as_a_repeat(self):
        identical = ({"mutual": {("scene", 1, 2, 42): (True, 1.0, 5.0)}}, {})
        with patch("scripts.verify_paired_results.check_pass", return_value=identical):
            with self.assertRaisesRegex(ValueError, "identical timings"):
                checked_passes(DEFAULT_FOLDERS)

    def test_replay_uses_method_width_and_checks_the_recorded_deadline(self):
        path = Path("results/dense_stream_dev/pairs.csv")
        _check_protocol(path, "native_stream_768", "dev", 768, 2.9)
        for width, budget in ((256, 2.9), (768, 5.3)):
            with self.subTest(width=width, budget=budget), self.assertRaisesRegex(ValueError, "settings"):
                _check_protocol(path, "native_stream_768", "dev", width, budget)

    def test_replay_rejects_duplicate_or_missing_trials_and_invalid_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            row = ["room", 1, 2, 42, "native_soft_rank", 1.0, "True"]
            for records in ([], [row, row], [row[:5] + ["nan", "True"]], [row[:6] + ["yes"]]):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["scene", "source", "target", "seed", "method", "verify_ms", "pose_success"])
                    writer.writerows(records)
                with self.subTest(records=records), self.assertRaises(ValueError):
                    _trial_groups([path], "native_soft_rank")
            with self.assertRaisesRegex(ValueError, "distinct"):
                _trial_groups([path, path], "native_soft_rank")


class FollowUpEvidenceTests(unittest.TestCase):
    def test_external_baseline_passes_and_documented_totals(self):
        first = check_external(Path("results/open3d_baseline"))
        replay = check_external(Path("results/open3d_baseline_replay"))
        totals = {}
        for method in first:
            rows = [*first[method].values(), *replay[method].values()]
            totals[method] = (sum(row[0] and row[1] <= 2.9 for row in rows),
                              sum(row[1] > 2.9 for row in rows))
        self.assertEqual(totals, {
            "mutual": (3074, 20),
            "native_shortlist_refit_large": (3924, 0),
            "open3d_ransac": (295, 757),
            "open3d_ransac_edge": (1735, 955),
            "open3d_ransac_pool_edge": (2928, 11),
            "open3d_fgr": (158, 2634),
        })

    def test_open3d_calibration_pooled_selection(self):
        table = pooled_calibration([load_folder(folder) for folder in FOLDERS])
        self.assertEqual(recommendation(table), EXPECTED_CAPS)
        self.assertEqual(EXPECTED_CAPS,
                         {"open3d_ransac": 20, "open3d_ransac_edge": 4096, "open3d_ransac_pool_edge": 5120})

    def test_unseen_scene_passes_and_documented_totals(self):
        first, first_pairs = check_unseen(Path("results/unseen_scenes"))
        replay, replay_pairs = check_unseen(Path("results/unseen_scenes_replay"))
        self.assertEqual(first_pairs, replay_pairs)
        self.assertEqual(len(first_pairs), 325)
        totals = {}
        for method in first:
            rows = [*first[method].values(), *replay[method].values()]
            totals[method] = (sum(row[0] and row[1] <= 2.9 for row in rows),
                              sum(row[1] > 2.9 for row in rows))
        self.assertEqual(totals, {"mutual": (116, 8), "fast_filter": (197, 415),
                                  "native_shortlist_refit_large": (624, 2)})
