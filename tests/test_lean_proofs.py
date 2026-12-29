import unittest
from pathlib import Path

from scripts.check_lean import THEOREMS, scan_sources

ROOT = Path(__file__).resolve().parents[1]


class LeanSourceTests(unittest.TestCase):
    def test_manifest_and_source_hygiene(self):
        declared, issues = scan_sources()
        self.assertEqual(issues, [])
        # The @[simp] attribute precedes this declaration on the same line.
        self.assertIn("Shomei.mem_inlierSet", declared)
        self.assertEqual(declared, set(THEOREMS))
        for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
            self.assertTrue((ROOT / "lean" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
