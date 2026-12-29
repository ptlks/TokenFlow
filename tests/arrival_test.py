"""Check the open-loop denominator, response classes and queue plot."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from arrival_report import load, validate, reference, stats, report


class OpenLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT/"results/arrival"
        cls.data = load(cls.folder/"arrival.jsonl")
        cls.prompts = reference()

    def test_rejection_not_counted_as_fast_completion(self):
        burst = deepcopy(self.data[0])
        rejected = burst["samples"][0]
        rejected.update(status=429,ok=False,e2e_ms=1)
        row = stats(burst)
        self.assertEqual(row["ok"],71)
        self.assertAlmostEqual(row["mean_ms"],sum(r["e2e_ms"] for r in burst["samples"][1:])/71)
        rejected["e2e_ms"] = 2
        self.assertEqual(row["ttft_p95_ms"],stats(burst)["ttft_p95_ms"])

    def test_inconsistent_trace(self):
        for field, value in (("active",5),("positions",9999),("at_ms",-1),("queued",1)):
            broken = deepcopy(self.data)
            broken[0]["series"][-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(broken,self.prompts)
        broken = deepcopy(self.data)
        broken[0]["samples"][0]["status"]=503
        with self.assertRaises(ValueError):
            validate(broken,self.prompts)
        with self.assertRaises(ValueError):
            validate(self.data[:-1],self.prompts)

    def test_report(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            report(self.data,out)
            for name in ("summary.csv","queue.svg"):
                self.assertEqual((out/name).read_text(encoding="utf8"),
                                 (self.folder/name).read_text(encoding="utf8"))
            tree = ElementTree.parse(out/"queue.svg")
            self.assertEqual(len(tree.findall(".//{*}polyline")),6)


if __name__ == "__main__":
    unittest.main()
