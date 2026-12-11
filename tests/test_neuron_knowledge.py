"""Scientific reference and offline embedding checks; no model inference."""
import json
from pathlib import Path
import re
import unittest
import numpy as np

from better_crf.editor.page import ROOT, make_html


class NeuronKnowledgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = json.loads((ROOT / "neuron_knowledge.json").read_text(encoding="utf-8"))
        cls.entries = cls.db["neurons"]

    def test_complete_model_identity_coverage(self):
        with np.load(ROOT.parent / "_model/geometry/position_priors.npz", allow_pickle=False) as z:
            self.assertEqual(set(self.entries), set(z["labels"].astype(str)))

    def test_all_notes_fit_fifty_unicode_characters(self):
        for name, entry in self.entries.items():
            with self.subTest(identity=name):
                self.assertLessEqual(len(entry["summary"]), 50)
                self.assertEqual(entry["summary_characters"], len(entry["summary"]))
                self.assertIn(entry["type"], entry["summary"])
                self.assertIn(entry["function"], entry["summary"])
                self.assertIn("；上", entry["summary"])
                self.assertIn("；下", entry["summary"])

    def test_connection_direction_matches_original_chemical_matrix(self):
        entry = self.entries["AVAL"]
        self.assertEqual(entry["upstream"][0], {"identity": "SAAVL", "em_section_weight": 56.0})
        self.assertEqual(entry["downstream"][0], {"identity": "PVCL", "em_section_weight": 21.0})
        self.assertNotIn("PHBL", self.entries)  # ranking uses the full network.

    def test_pharyngeal_partners_exclude_glia_and_self(self):
        entry = self.entries["M4"]
        self.assertEqual([n["identity"] for n in entry["upstream"]], ["I5", "I6"])
        self.assertEqual([n["identity"] for n in entry["downstream"]], ["I4", "I5"])
        for name, row in self.entries.items():
            self.assertTrue(all(n["identity"] != name for direction in ("upstream", "downstream")
                                for n in row[direction]))

    def test_motor_aliases_use_real_reference_rows(self):
        entry = self.entries["AS1"]
        self.assertTrue(entry["upstream"])
        self.assertTrue(entry["downstream"])
        self.assertTrue(all(not re.match(r"^(AS|DA|DB|DD|VA|VB|VD)0\d", n["identity"])
                            for row in self.entries.values() for direction in ("upstream", "downstream")
                            for n in row[direction]))

    def test_uncertainty_and_left_right_function_are_explicit(self):
        self.assertEqual(self.entries["URBL"]["function_status"], "unknown")
        self.assertEqual(self.entries["URBL"]["function"], "功能未明")
        self.assertEqual(self.entries["URYDL"]["function_status"], "tentative")
        self.assertIn("升高", self.entries["ASEL"]["function"])
        self.assertIn("降低", self.entries["ASER"]["function"])
        self.assertEqual(self.entries["AWCL"]["function"], self.entries["AWCR"]["function"])

    def test_all_provenance_ids_resolve(self):
        for entry in self.entries.values():
            self.assertIn("Cook2019", entry["sources"])
            for key in entry["sources"]:
                self.assertIn(key, self.db["sources"])
                self.assertTrue(self.db["sources"][key]["url"].startswith("https://"))
        self.assertTrue(self.db["method"]["display_only"])
        self.assertEqual(self.db["sources"]["Cook2019"]["direction"],
                         "row=presynaptic; column=postsynaptic")

    def test_live_page_embeds_all_data_and_client_without_fetch(self):
        html = make_html("/* test bundle */")
        found = re.search(r'<script id="crf21-knowledge-data" type="application/json">(.*?)</script>',
                          html, re.S)
        self.assertIsNotNone(found)
        self.assertEqual(json.loads(found.group(1)), self.db)
        client = (ROOT / "annotation_knowledge_ui.js").read_text(encoding="utf-8")
        self.assertNotIn("fetch(", client)
        self.assertIn('id="knowledge-summary"', html)
        self.assertIn("window.createNeuronKnowledgePanel", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
