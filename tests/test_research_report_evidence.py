import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/write_research_report.py"
SPEC = importlib.util.spec_from_file_location("research_report_writer", SCRIPT)
WRITER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WRITER)


class ResearchReportEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.result = {"contract_hash": "research", "provenance": {"feature_contract_hash": "features"}}
        self.review = {
            "cases": [{"case_id": "case1", "images": {"evidence_sheet": "case1/sheet.png"}}],
            "files_sha256": {"case1/sheet.png": "sheet-hash"},
            "categories": {"crowding": {"status": "selected"}, "occlusion": {"status": "no_case"}},
        }
        self.notes = {
            "research_contract_hash": "research", "review_manifest_sha256": "manifest-hash",
            "reviewed_cases": [{"case_id": "case1", "evidence_sheet_sha256": "sheet-hash",
                "inspection_scope": "Six sampled images and the aligned prediction timeline.",
                "observations": ["Two birds overlap in the selected crop; motion was not inspected."]}],
            "no_case_categories": ["occlusion"],
            "interpretation": {"limits": "The selected images do not establish a causal explanation."},
        }

    def test_complete_inspection_binds_actual_evidence(self):
        result = WRITER.checked_review_notes(self.notes, self.review, "manifest-hash", self.result)
        self.assertEqual(set(result), {"case1"})

    def test_missing_or_wrong_case_inspection_rejected(self):
        mutations = [
            lambda n: n.update(reviewed_cases=[]),
            lambda n: n["reviewed_cases"].append(copy.deepcopy(n["reviewed_cases"][0])),
            lambda n: n["reviewed_cases"][0].update(evidence_sheet_sha256="other"),
            lambda n: n["reviewed_cases"][0].update(observations=[]),
            lambda n: n.update(no_case_categories=[]),
            lambda n: n.update(review_manifest_sha256="other"),
        ]
        for mutation in mutations:
            notes = copy.deepcopy(self.notes)
            mutation(notes)
            with self.subTest(notes=notes), self.assertRaises(ValueError):
                WRITER.checked_review_notes(notes, self.review, "manifest-hash", self.result)

    def test_corrupt_supplement_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.json"
            path.write_text("measured data")
            manifest = {"research_contract_hash": "research", "feature_contract_hash": "features",
                        "files_sha256": {"counts.json": WRITER.digest(path)}}
            WRITER.checked_artifacts(directory, manifest, self.result)
            path.write_text("different data")
            with self.assertRaises(ValueError):
                WRITER.checked_artifacts(directory, manifest, self.result)


if __name__ == "__main__":
    unittest.main()
