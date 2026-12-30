import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadataTests(unittest.TestCase):
    def test_zenodo_metadata_matches_manuscript_and_license(self):
        metadata = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        manuscript = (ROOT / "docs" / "paper" / "main.tex").read_text(encoding="utf-8")
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")

        self.assertEqual(metadata["upload_type"], "publication")
        self.assertEqual(metadata["publication_type"], "preprint")
        self.assertEqual(metadata["access_right"], "open")
        self.assertEqual(metadata["license"], "mit")
        self.assertTrue(metadata["description"].strip())
        self.assertTrue(metadata["keywords"])
        self.assertIn("Geometric Screening and Pose Retention", metadata["title"])
        self.assertIn("Geometric Screening and Pose Retention", manuscript)

        creator = metadata["creators"][0]
        self.assertEqual(creator["name"], "Chetri, Ankit")
        self.assertEqual(creator["orcid"], "0009-0004-2672-3503")
        self.assertEqual(creator["affiliation"], "Manipal University Jaipur, India")
        self.assertIn("Ankit Chetri", manuscript)
        self.assertIn(creator["orcid"], manuscript)
        self.assertIn("Manipal University Jaipur", manuscript)

        self.assertTrue(license_text.startswith("MIT License"))
        identifiers = {item["identifier"] for item in metadata["related_identifiers"]}
        self.assertIn("https://github.com/Debyte404/SHOMEI", identifiers)
        self.assertIn("https://github.com/Debyte404/SHOMEI", metadata["description"])

        version_line = f'version = "{metadata["version"]}"'
        self.assertIn(version_line, (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(version_line, (ROOT / "lean" / "lakefile.toml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
