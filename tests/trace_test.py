"""Audit the denominator and independent skip reconstruction without a GPU."""
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from trace_report import score, match, questions
from blocking import explain


class Audit(unittest.TestCase):
    def test_last_resource_opportunity(self):
        # Request 2 needs 50. First an older job takes the last room, then
        # a newer job does. A release exactly at the deadline is too late.
        events = ["TF2 100 2 4 2000 2000 0","A 1 0 0 59 1","A 2 0 0 49 1",
                  "T 0 1 1 0","T 1 1 1 0","A 3 2 2 19 1","T 2 2 1 0 3 0",
                  "T 3 2 1 0 3 0","F 1 4 3","A 4 4 4 19 1","T 4 2 3 0 4 0",
                  "F 3 2000 4","T 2000 1 4 0"]
        row, = explain("\n".join(events), {2})
        self.assertEqual(row,dict(trace_id=2,last="newer",full=1,tight=2,older=1,newer=1,idle=0))

    def test_unobserved_times_are_not_a_correct_forecast(self):
        rows = [dict(expired=1,point_ms=300,no_future_ms=None),
                dict(expired=1,point_ms=10,no_future_ms=2000),
                dict(expired=0,point_ms=5,no_future_ms=2500)]
        r = score(rows,"no_future_ms")
        self.assertEqual([r[k] for k in ("observed","unknown","point_errors_same_rows",
                                         "corrected","regressed","fp","fn")],[2,1,1,1,1,1,0])

    def test_resource_opportunity_is_a_subset_of_skips(self):
        # Jobs 3 and 4 both overtake 2. At t=1 job 2 cannot fit. At t=3
        # enough KV has been freed, so only job 4 takes a feasible turn.
        def row(k,reserve,start,wait,skips):
            return dict(trace_id=k,prompt=reserve-1,limit=1,arrival_ms=start,point_ms=wait,
                        actual_ms=wait,expired=0,skips=skips,sampled=1,service_ms=2)
        rows = {i:row(i,2,0,0,0) for i in range(1,25)}
        rows.update({25:row(25,61,0,0,0),26:row(26,50,.5,5.5,2),
                     27:row(27,25,1,0,0),28:row(28,60,3,0,0)})
        rows.update({i:row(i,2,i,0,0) for i in range(29,97)})
        events = ["TF1 100 4 4 2000 2000","T 0 1 25 0","T 1 2 25 0 27 0",
                  "T 3 1 28 0","T 6 1 26 2"]+[f"T {i} 1 {i} 0" for i in range(29,97)]
        samples = [dict(status=200,trace_id=r["trace_id"],index=r["trace_id"]-25,
                        predicted_wait_ms=r["point_ms"],wait_ms=r["actual_ms"],limit=1,tokens=1,
                        finish="length",skips=r["skips"],prompt=r["prompt"],service_ms=2)
                   for i,r in rows.items() if i>=25]
        b = dict(trial=1,config=dict(budget=100),samples=samples,policy="adaptive")
        item = match(b,"\n".join(events),rows)[1]
        self.assertEqual((item["overtaken_by"],item["displaced_by"]),("3 4","4"))
        b["policy"]="adaptive-turn"
        events[0]="TF2 100 4 4 2000 2000 1"
        with self.assertRaisesRegex(ValueError,"protected turn"):
            match(b,"\n".join(events),rows)

    def test_archived_holdout(self):
        previous = {r[0] for r in questions()}
        for path in (ROOT/"results").glob("*/*.jsonl"):
            if path.parent.name in ("turns","dispatch","replications"):
                continue
            for line in path.read_text(encoding="utf8").splitlines():
                record = json.loads(line)
                if isinstance(record,dict):
                    previous.update(s.get("id") for s in record.get("samples",[]))
        for folder,trial in [("turns",1)]+[("replications",i) for i in range(1,5)]:
            path = ROOT/"results"/folder/f"{trial}-adaptive.jsonl"
            b = json.loads(path.read_text(encoding="utf8"))
            ids = {r["id"] for r in b["samples"]}
            self.assertEqual(len(ids),72)
            self.assertFalse(previous.intersection(ids))
            previous.update(ids)

    def test_archived_displacement(self):
        for name in ("turns","replications"):
            self.check_protection(ROOT/"results"/name)

    def check_protection(self,folder):
        with (folder/"requests.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                passed = row["overtaken_by"].split()
                lost = row["displaced_by"].split()
                self.assertTrue(set(lost)<=set(passed))
                if row["policy"]=="adaptive-turn":
                    self.assertFalse(set(passed[1:]).intersection(lost))
                if row["policy"]=="adaptive-one":
                    self.assertLessEqual(len(passed),1)


if __name__=="__main__":
    unittest.main()
