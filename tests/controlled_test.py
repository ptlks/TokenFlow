"""Check frozen-cost replay fixtures and isolate the hidden service duration."""
import csv
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from controlled import trace, cases, SKIPS, WAITS
from mixed_report import load


class FixedCosts(unittest.TestCase):
    def test_trace(self):
        rows = load(ROOT / "results/mixed/mixed.jsonl")[1]["samples"]
        modified = [dict(s, service_ms=s["service_ms"]+3000) for s in rows]
        for key in ("mean_ms", "cap_ms", "median_ms"):
            def columns(source):
                return [line.split() for line in trace(source,key).splitlines()[1:]]
            first, second = columns(rows), columns(modified)
            self.assertEqual([r[:-1] for r in first], [r[:-1] for r in second])
            self.assertTrue(all(int(b[-1])-int(a[-1])==3000 for a,b in zip(first,second)))
            self.assertEqual([int(r[1]) for r in first], list(range(0,120,5)))

    def test_matrix(self):
        configs = list(cases())
        self.assertEqual(len(set(configs)), 3 + 2 * (1 + (len(SKIPS)-1)*len(WAITS)))
        path = ROOT / "results/controlled/summary.csv"
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(configs)*3)
        for trial, count in (("1",120), ("2",120), ("all",240)):
            group = [r for r in rows if r["trial"]==trial]
            self.assertEqual(len(group), len(configs))
            for case, row in zip(configs,group,strict=True):
                self.assertEqual(row["policy"],case.policy)
                self.assertEqual(row["forecast"],case.forecast)
                self.assertEqual(int(row["skip"]),case.skip)
                self.assertEqual(int(row["wait"]),case.wait)
                self.assertEqual(int(row["n"]),count)
                if case.policy=="adaptive":
                    self.assertLessEqual(int(row["max_skips"]),case.skip)
                if case.skip==0:
                    for k in ("mean_ms","p95_ms","max_wait_ms","reordered_pairs"):
                        self.assertEqual(row[k],group[0][k])


if __name__=="__main__":
    unittest.main()
