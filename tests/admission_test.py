"""Offline checks for admission accounting, including clients who received 429."""
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from admission_report import audit, audit_table, coverage_ms, load, render, summarize, validate
import checkpoint
from mixed_report import write_csv
from chat import ask


class AdmissionReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT/"results/admission"
        cls.data = load(cls.folder/"admission.jsonl")

    def test_all_attempts_count(self):
        for b in self.data:
            r = summarize([b])
            self.assertEqual(r["sent"],r["on_time"]+r["late"]+r["rejected"])
            self.assertEqual(r["completed"],sum(r[f"completed_{k}"] for k in (32,96,256)))
            self.assertEqual(r["on_time"],sum(r[f"on_time_{k}"] for k in (32,96,256)))
            for cap in (32,96,256):
                self.assertLessEqual(r[f"on_time_{cap}"],r[f"completed_{cap}"])
                self.assertEqual(sum(s["limit"]==cap for s in b["samples"]),24)
            self.assertEqual(r["rejected"],r["queue_full"]+r["queue_expired"]+r["queue_predicted"])
            self.assertLessEqual(r["ttft_p95_ms"],r["ttft_p99_ms"])
            self.assertLessEqual(r["e2e_p95_ms"],r["e2e_p99_ms"])
            for percent in (50,95,99):
                threshold = r[f"coverage_{percent}_ms"]
                if threshold is None:
                    self.assertLess(100*r["completed"],percent*r["sent"])
                else:
                    times = [s["ttft_ms"] for s in b["samples"] if s["status"]==200]
                    self.assertLess(100*sum(x<threshold for x in times),percent*r["sent"])
                    self.assertGreaterEqual(100*sum(x<=threshold for x in times),percent*r["sent"])
            self.assertAlmostEqual(r["on_time_pct"],r["on_time"]*100/72)
            if b["mode"]!="off":
                self.assertLess(r["max_wait_ms"],2000)

    def test_coverage_uses_all_attempts_and_observed_times(self):
        times = [12,18,18,50]
        self.assertEqual(coverage_ms(times,5,50),18)
        self.assertEqual(coverage_ms(times,5,80),50)
        self.assertIsNone(coverage_ms(times,5,81))
        self.assertEqual(coverage_ms(times,4,99),50)

    def test_missing_per_token_timing(self):
        data = deepcopy(self.data)
        sample = next(s for b in data for s in b["samples"] if s.get("tokens",0)>1)
        del sample["tpot_ms"]
        with self.assertRaisesRegex(ValueError,"per-token timing"):
            validate(data)

    def test_invalid_429(self):
        for field, value in (("reason","queue_full"), ("predicted_wait_ms",1999),
                             ("ttft_ms",1), ("max_queue_ms",4000)):
            data = deepcopy(self.data)
            denied = next(s for b in data for s in b["samples"] if s.get("reason")=="queue_predicted")
            denied[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(data)
        data = deepcopy(self.data)
        data[0]["counts"]["queue_full"]+=1
        with self.assertRaises(ValueError):
            validate(data)

    def test_late_admission_and_incomplete_runs(self):
        data = deepcopy(self.data)
        sample = next(s for b in data if b["mode"]=="expire" for s in b["samples"] if s["status"]==200)
        sample.update(wait_ms=2000,e2e_ms=9000)
        for bad in [data,self.data[1:],self.data[::-1]]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(self.data,out,load(self.folder/"shadow.jsonl",shadow=True))
            for name in ("index.html","summary.csv"):
                self.assertEqual((self.folder/name).read_text(encoding="utf8"),
                                 (out/name).read_text(encoding="utf8"))
            page = (out/"index.html").read_text(encoding="utf8")
            self.assertNotIn("/*DATA*/",page)
            self.assertIn('"mode":"shadow"',page)
            self.assertNotIn(self.data[0]["samples"][0]["id"],page)

    def test_shadow_cutoff(self):
        rows = [{"predicted_wait_ms":2000,"reason":"queue_expired"},
                {"predicted_wait_ms":2300},{"predicted_wait_ms":1999,"reason":"queue_expired"},
                {"predicted_wait_ms":0},{"reason":"queue_full"}]
        result = audit(rows,2000)
        self.assertEqual([result[k] for k in ("tp","fp","fn","tn","missing")],[1]*5)
        self.assertEqual(result["precision"],.5)
        self.assertIsNone(audit([rows[3]],2000)["recall"])
        self.assertIsNone(audit([rows[3]],2000)["precision"])

    def test_shadow_archive(self):
        records = load(self.folder/"shadow.jsonl",shadow=True)
        for b in records:
            self.assertEqual(b["counts"]["queue_predicted"],0)
        scores = audit_table(records)
        for s in scores:
            self.assertEqual(s["tp"]+s["fp"]+s["fn"]+s["tn"],s["n"])
            self.assertEqual(s["n"]+s["missing"],144 if s["trial"]=="all" else 72)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"shadow.csv"
            write_csv(path,scores)
            self.assertEqual(path.read_text(encoding="utf8"),(self.folder/path.name).read_text(encoding="utf8"))
        with self.assertRaises(ValueError):
            validate(records)

    def test_chat_429(self):
        for reason, expected in [("queue_full","已满"),("queue_predicted","预计排队"),
                                 ("queue_expired","超时")]:
            info = dict(reason=reason,predicted_wait_ms=2010,wait_ms=2002,max_queue_ms=2000)
            conn = MagicMock()
            response = io.BytesIO(json.dumps(info).encode())
            response.status = 429
            conn.getresponse.return_value = response
            with patch("chat.http.client.HTTPConnection",return_value=conn):
                with self.assertRaisesRegex(RuntimeError,expected):
                    ask(1,[],32)
            conn.close.assert_called_once()

    def test_pairing_excludes_already_admitted(self):
        samples = [
            {"predicted_wait_ms": 0},
            {"predicted_wait_ms": 2000, "review_at_ms": 1010, "reviewed_wait_ms": 1850},
            {"predicted_wait_ms": 1500, "review_at_ms": 1000, "reviewed_wait_ms": 2000,
             "reason": "queue_expired"},
        ]
        earlier, later = checkpoint.paired(samples)
        self.assertEqual((earlier["n"],later["n"]),(2,2))
        self.assertEqual((earlier["fp"],earlier["fn"]),(1,1))
        self.assertEqual((later["tp"],later["tn"]),(1,1))
        self.assertEqual((later["corrected"],later["regressed"]),(2,0))
        samples[1]["predicted_wait_ms"],samples[1]["reviewed_wait_ms"] = 1950,2000
        first,review = checkpoint.paired(samples)
        self.assertEqual(first["fp"]+first["fn"],review["fp"]+review["fn"])
        self.assertEqual((review["corrected"],review["regressed"]),(1,1))

    def test_checkpoint_archive(self):
        data = checkpoint.load(self.folder/"checkpoint.jsonl")
        before, after = checkpoint.table(data)[-2:]
        self.assertEqual(before["fp"]+before["fn"]-after["corrected"]+after["regressed"],
                         after["fp"]+after["fn"])
        old_ids = {s["id"] for b in self.data for s in b["samples"]}
        self.assertFalse(old_ids.intersection(s["id"] for b in data for s in b["samples"]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"checkpoint.csv"
            write_csv(out,checkpoint.table(data))
            self.assertEqual(out.read_text(encoding="utf8"),(self.folder/out.name).read_text(encoding="utf8"))
            sample = next(r for r in data[0]["samples"] if "review_at_ms" in r)
            sample["review_at_ms"] = 999.99
            bad = Path(tmp)/"broken.jsonl"
            bad.write_text("\n".join(map(json.dumps,data)),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"checkpoint clock"):
                checkpoint.load(bad)


if __name__=="__main__":
    unittest.main()
