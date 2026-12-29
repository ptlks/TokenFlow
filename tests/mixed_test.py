"""No GPU needed. Check integrity, denominators and the mixed-budget report."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import tempfile
from contextlib import redirect_stdout
import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from mixed import WIDTH, budgets
from mixed_report import load, validate, sampled, quantile, tables, report


class MixedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load(ROOT / "results/mixed/mixed.jsonl")

    def test_warmup_and_repeats(self):
        perf, estimates = tables(self.records)
        self.assertEqual(len(perf), 15)
        self.assertEqual(len(estimates), 21)
        for row in perf:
            self.assertEqual(row["n"], 240 if row["trial"] == "all" else 120)
        counts = [s for b in self.records if b["policy"] == "fcfs" and b["batch"]
                  for s in b["samples"]]
        for row in estimates:
            if row["trial"] == "all":
                self.assertEqual(row["n"], sum(sampled(s) > 32 for s in counts)
                                 if row["unit"] == "after32" else 240)
        other = deepcopy(self.records)
        other[0]["samples"][0]["service_ms"] += 1000
        self.assertEqual((perf, estimates), tables(other))

    def test_missing_and_reordered_records(self):
        with self.assertRaises(ValueError):
            validate(self.records[1:])
        with self.assertRaises(ValueError):
            validate(self.records[::-1])
        for key, value in [("id", "wrong"), ("index", 42), ("lag_ms", float("nan")),
                           ("skips", 5), ("predicted_steps", 0), ("limit", 20), ("ok", False)]:
            records = deepcopy(self.records)
            records[-1]["samples"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(records)

    def test_burst_accounting(self):
        for key in ("completed", "tokens", "rejected", "reorders"):
            records = deepcopy(self.records)
            records[0]["counts"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(records)
        records = deepcopy(self.records)
        records[-1]["duration_ms"] += 5
        with self.assertRaises(ValueError):
            validate(records)

    def test_step_convention(self):
        self.assertEqual(sampled({"finish": "length", "tokens": 32}), 32)
        self.assertEqual(sampled({"finish": "stop", "tokens": 31}), 32)
        self.assertAlmostEqual(quantile([100,0], .95), 95)
        for caps in budgets():
            self.assertEqual(len(caps), WIDTH)
            self.assertEqual([caps.count(c) for c in (32,96,256)], [8,8,8])

    def test_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            report(self.records, out)
            for file in ("summary.csv", "predictions.csv", "index.html"):
                self.assertEqual((out/file).read_text(encoding="utf8"),
                                 (ROOT/"results/mixed"/file).read_text(encoding="utf8"))
            html = (out/"index.html").read_text(encoding="utf8")
            self.assertNotIn("/*DATA*/", html)
            self.assertNotIn(self.records[1]["samples"][0]["id"], html)
            self.assertIn("adaptive-cap", html)


if __name__ == "__main__":
    unittest.main()
