import re
import unittest
from pathlib import Path

from scripts.check_lean import THEOREMS

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "lean" / "Shomei"


class LeanSourceTests(unittest.TestCase):
    def test_manifest_and_source_hygiene(self):
        text = "\n".join(path.read_text(encoding="utf-8")
                         for path in sorted(SRC.glob("*.lean")))
        code = re.sub(r"/-.*?-/", "", text, flags=re.S)
        code = re.sub(r"--.*", "", code)
        self.assertIsNone(re.search(r"\b(sorry|admit|axiom)\b", code))
        declared = {"Shomei." + match.group(1)
                    for match in re.finditer(
                        r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.M)}
        self.assertEqual(declared, set(THEOREMS))
        for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
            self.assertTrue((ROOT / "lean" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
