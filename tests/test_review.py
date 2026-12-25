import unittest

from review import ROOT, MODEL, EVAL, read, check_split, check_panel, check_clusters, check_test_sequences


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.paper = read(EVAL / "paper.csv")
        self.deployment = read(EVAL / "deployment.csv")
        self.inputs = check_split()

    def test_row_order_independent(self):
        rows = check_panel(self.paper[::-1], self.deployment[1:] + self.deployment[:1], self.inputs)
        self.assertEqual(rows, check_panel(self.paper, self.deployment, self.inputs))

    def test_reported_correlations(self):
        rows = check_panel(self.paper, self.deployment, self.inputs)
        expected = {
            ("paper", "GEM-DTA", "nM"): 0.936763,
            ("paper", "DeepConvDTI", "nM"): 0.266693,
            ("paper", "AIBind", "nM"): 0.264211,
            ("paper", "DrugBAN", "nM"): 0.238876,
            ("paper", "MGraphDTA", "nM"): 0.172245,
            ("deployment", "GEM-DTA", "pIC50"): 0.887282,
            ("deployment", "GEM-DTA", "nM"): 0.752959,
        }
        self.assertEqual({(s, m, u): round(r, 6) for s, m, u, _, r in rows}, expected)

    def test_changed_predictions_are_recomputed(self):
        for row in self.paper:
            row["GEM-DTA_nM"] = row["observed_nM"]
        rows = check_panel(self.paper, self.deployment, self.inputs)
        self.assertAlmostEqual(rows[0][-1], 1.0)

    def test_external_sequence_under_another_id(self):
        targets = read(MODEL / "data/targets.csv")
        tag = targets[0]["target_id"].rsplit("_", 1)[-1]
        for split in ("train", "valid"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "development sequence"):
                check_test_sequences({"another_name_" + tag: split}, targets)

    def test_duplicate_pair(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_panel(self.paper + self.paper[:1], self.deployment, self.inputs)

    def test_missing_pair(self):
        with self.assertRaisesRegex(ValueError, "grid"):
            check_panel(self.paper[:-1], self.deployment, self.inputs)

    def test_unit_error(self):
        self.paper[0]["observed_nM"] = str(float(self.paper[0]["observed_nM"]) / 1000)
        with self.assertRaisesRegex(ValueError, "activity mismatch"):
            check_panel(self.paper, self.deployment, self.inputs)

    def test_bad_score(self):
        self.paper[0]["AIBind"] = "nan"
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            check_panel(self.paper, self.deployment, self.inputs)

    def test_clusters(self):
        rows = read(ROOT / "02_clustering/clusters.csv")
        self.assertEqual(check_clusters(rows)[5], 35)
        rows[-1]["record_id"] = rows[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_clusters(rows)


if __name__ == "__main__":
    unittest.main()
