import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_sequences"))
from prepare import read_fasta


class FastaTests(unittest.TestCase):
    def test_multiline(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "example.fa"
            path.write_text(">demo example\nAcD\ne\n>second\nGLY\n", encoding="utf-8")
            self.assertEqual(read_fasta(path), {"demo": "ACDE", "second": "GLY"})

    def test_invalid(self):
        for text in [">a\nG\n>a\nL", ">a\n>b\nL", "G", ">../test\nA", ">a\n123"]:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "example.fa"
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_fasta(path)


if __name__ == "__main__":
    unittest.main()
