"""Offline checks using the published measurements. Run from the repository root."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from budget_report import load, percentile, render


class BudgetReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = Path("results/budget")
        for name in ("budget.jsonl", "bounded.jsonl"):
            (self.folder / name).write_bytes((self.source / name).read_bytes())

    def test_summary(self):
        self.assertEqual(percentile(list(range(120, 0, -1)), 95), 114)
        render(self.folder)
        self.assertEqual((self.folder / "budget.csv").read_text(),
                         (self.source / "budget.csv").read_text())

    def test_bad_data(self):
        path = self.folder / "bounded.jsonl"
        original = path.read_text().splitlines()
        for key, value in (("skips", 5), ("id", "unpaired"), ("ok", False)):
            row = json.loads(original[0])
            row["samples"][0][key] = value
            path.write_text("\n".join([json.dumps(row), *original[1:]]))
            with self.assertRaises(ValueError):
                load(self.folder)
        path.write_text("\n".join(original[:-1]))
        with self.assertRaises(ValueError):
            load(self.folder)


if __name__ == "__main__":
    unittest.main()
