import unittest

from review import ROOT, EVAL, read, check_split, check_panel, check_clusters


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.paper = read(EVAL / "paper.csv")
        self.deployment = read(EVAL / "deployment.csv")
        self.inputs = check_split()

    def test_row_order_independent(self):
        rows = check_panel(self.paper[::-1], self.deployment[1:] + self.deployment[:1], self.inputs)
        self.assertAlmostEqual(rows[0][-1], 0.93676295686)
        self.assertNotAlmostEqual(rows[-1][-1], rows[0][-1])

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
