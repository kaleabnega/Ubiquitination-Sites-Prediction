"""Small deterministic checks for the hCKSAAP split audit."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_hcksaap_split.py"
SPEC = importlib.util.spec_from_file_location("audit_hcksaap_split", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class AuditTests(unittest.TestCase):
    def test_isoform_family_and_raw_overlap(self):
        self.assertEqual(AUDIT.canonical_family("Q96PU5x8"), "Q96PU5")
        train = [("Q96PU5", 17, "A" * 81, 1)]
        test = [("Q96PU5x8", 17, "A" * 81, 0)]
        report = AUDIT.raw_overlap(train, test)
        self.assertEqual(report["test_exact_accession_overlap"], 0)
        self.assertEqual(report["test_canonical_family_overlap"], 1)

    def test_alignment_threshold_uses_shorter_full_protein(self):
        with tempfile.TemporaryDirectory() as directory:
            alignment = Path(directory) / "alignments.tsv"
            alignment.write_text(
                "P1\tP2\t30\t0.8\t0.4\t100\t200\t1e-10\n"
                "P2\tP3\t29\t0.8\t0.8\t100\t100\t1e-10\n"
            )
            count, edges = AUDIT.homology_edges(alignment, 0.3, 0.8)
            self.assertEqual(count, 2)
            self.assertEqual(edges, [("P1", "P2")])

    def test_grouped_folds_do_not_split_groups(self):
        rows = []
        groups = {}
        for index in range(10):
            accession = f"P{index}"
            groups[accession] = f"G{index // 2}"
            rows.append({"source_id": str(index), "accession": accession,
                         "label": index % 2})
        result = AUDIT.assign_folds(rows, groups, 5, 42)
        assignments = {}
        for site in result["sites"]:
            group = groups[site["accession"]]
            if group in assignments:
                self.assertEqual(assignments[group], site["fold"])
            assignments[group] = site["fold"]

    def test_homology_group_excludes_unverified_alignment_accession(self):
        verified_rows = [
            {"accession": "P1", "window_49": "A" * 49},
            {"accession": "P2", "window_49": "B" * 49},
        ]
        groups = AUDIT.group_components(
            {"P1", "P2"}, [("P1", "C9JFE4"), ("P1", "P2")], verified_rows
        )
        self.assertEqual(groups["P1"], groups["P2"])
        self.assertNotIn("C9JFE4", groups)

    def test_many_small_groups_balance_all_folds(self):
        rows = []
        groups = {}
        for index in range(50):
            accession = f"P{index}"
            groups[accession] = accession
            for label in (0, 1):
                rows.append({"source_id": f"{index}:{label}",
                             "accession": accession, "label": label})
        result = AUDIT.assign_folds(rows, groups, 5, 42)
        for negative, positive in result["fold_support"]:
            self.assertGreaterEqual(negative, 8)
            self.assertGreaterEqual(positive, 8)


if __name__ == "__main__":
    unittest.main()
