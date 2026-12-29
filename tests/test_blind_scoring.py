import unittest

from scripts.verify_blind_benchmark import measure, outcome, transform, validate_rows
from shomei.blind_benchmark import BUDGETS, POSE


IDENTITY = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)


class BlindScoringTests(unittest.TestCase):
    def test_pose_threshold_and_deadline_are_inclusive(self):
        pose = dict(zip(POSE, (1, 0, 0, 0.30, 0, 1, 0, 0, 0, 0, 1, 0)))
        row = {"status": "pose", "budget_ms": 2.9, "verify_ns": 2_900_000, **pose}
        self.assertEqual(outcome(row, IDENTITY), (True, True, False, 2_900_000))
        row["verify_ns"] += 1
        self.assertEqual(outcome(row, IDENTITY), (True, False, True, 2_900_001))

    def test_no_pose_is_never_an_identity_guess(self):
        row = {"status": "no_pose", "budget_ms": 2.9, "verify_ns": 1}
        self.assertEqual(measure(row, IDENTITY), (None, None))
        self.assertEqual(outcome(row, IDENTITY), (False, False, False, 1))

    def test_reflection_is_rejected(self):
        pose = dict(zip(POSE, IDENTITY))
        pose["t00"] = -1
        with self.assertRaisesRegex(ValueError, "not proper"):
            transform(pose)

    def test_missing_duplicate_and_unpaired_input_are_rejected(self):
        roster = {("sequence", 0, 1): IDENTITY}
        options = {str(budget): {"method": (1,)} for budget in BUDGETS}
        rows = [{"scene": "sequence", "source": 0, "target": 1, "seed": 42,
                 "budget_ms": budget, "method": "method", "setting": 1, "queries": 768,
                 "pool": 32, "match_ns": 500, "verify_ns": 25} for budget in BUDGETS]
        self.assertEqual(validate_rows(rows, roster, (42,), options)[("sequence", 0, 1)],
                         (768, 32, 500))
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate_rows(rows[:-1], roster, (42,), options)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_rows(rows + rows[:1], roster, (42,), options)
        rows[1]["pool"] = 31
        with self.assertRaisesRegex(ValueError, "Different matching inputs"):
            validate_rows(rows, roster, (42,), options)


if __name__ == "__main__":
    unittest.main()
