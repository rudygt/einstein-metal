# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from review import review


class ScientificReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for folder in ("stock", "repeat", "direct", "baseline"):
            path = self.root / folder
            path.mkdir()
            for item in ("bank", "series.bin4", "zap", "worker"):
                (path / item).write_text(item)
            (path / "stderr.txt").write_text("called boinc_finish(0)")
            self.write(folder, "1 2 3 4 5 9.12121 8")

    def write(self, folder, data):
        (self.root / folder / "results.cand0").write_text(f"% Date: {folder}\n{data}\n%DONE%\n")

    def test_precision(self):
        self.assertTrue(review(self.root)["within_stock_precision"])
        self.write("direct", "1 2 3 4 5 9.12122 8")
        self.assertFalse(review(self.root)["within_stock_precision"])
        self.write("repeat", "1 2 3 4 5 9.12122 8")
        self.assertTrue(review(self.root)["within_stock_precision"])
        self.write("direct", "1 2 3 4 5 9.12123 8")
        self.assertFalse(review(self.root)["within_stock_precision"])
        self.write("direct", "1.01 2 3 4 5 9.12121 8")
        self.assertFalse(review(self.root)["within_stock_precision"])

    def test_incomplete(self):
        self.write("direct", "1 2 3 4 5 nan 8")
        with self.assertRaises(ValueError):
            review(self.root)
        (self.root / "direct/results.cand0").write_text("1 2 3 4 5 6 8\n")
        with self.assertRaises(ValueError):
            review(self.root)

    def test_different_input(self):
        (self.root / "direct/zap").write_text("changed")
        with self.assertRaises(ValueError):
            review(self.root)


    def test_adaptive_output(self):
        from verify_replay import compare_runs
        baseline = self.root / "baseline"
        current = self.root / "direct"
        self.write("direct", "1 2 3 4 5 9.12122 8")
        self.assertEqual(compare_runs(baseline, current)["max_printed_units"][5], 1)
        for row in ("1 2 3 4 5 9.12123 8", "1 2 3 4 5 9.12121 4", "2 2 3 4 5 9.12121 8"):
            self.write("direct", row)
            with self.assertRaises(ValueError):
                compare_runs(baseline, current)
        # A wider score limit never excuses a changed identity or harmonic count.
        self.write("direct", "1 2 3 4 5 9.12123 8")
        self.assertEqual(compare_runs(baseline, current, 2)["max_printed_units"][5], 2)
        for row in ("1 2 3 4 5 9.12124 8", "1 2 3 4 5 9.12121 4", "2 2 3 4 5 9.12121 8"):
            self.write("direct", row)
            with self.assertRaises(ValueError):
                compare_runs(baseline, current, 2)


if __name__ == "__main__":
    unittest.main()
