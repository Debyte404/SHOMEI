import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.verify_paired_results import DEFAULT_FOLDERS, checked_passes, paired_changes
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
