"""Audit paired histories, independently count SLO outcomes and rebuild the archive."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import width_report as report
from history_load import name
from timing_report import slowest,timed_batch

SOURCE=ROOT/"results/width"


class Width(unittest.TestCase):
    def test_completion_bounds(self):
        first=dict(index=2,sent_ms=100.,wait_ms=20.,service_ms=40.,e2e_ms=65.)
        follow=dict(sent_ms=120.,wait_ms=10.,service_ms=60.,e2e_ms=78.,reused=0)
        bounds=report.followup_window(first,follow)
        self.assertEqual(bounds["admit_order"],"before")
        self.assertAlmostEqual(bounds["admit_gap_min_ms"],-35.4)
        self.assertAlmostEqual(bounds["admit_gap_max_ms"],-21.6)
        follow["reused"]=64
        with self.assertRaisesRegex(ValueError,"reuse before"):
            report.followup_window(first,follow)
        follow["sent_ms"]=150.
        self.assertEqual(report.followup_window(first,follow)["admit_order"],"uncertain")
        # The client sent this follow-up before receiving the first reply,
        # but the queue held it past the latest possible server completion.
        follow.update(wait_ms=20.,e2e_ms=88.)
        self.assertEqual(report.followup_window(first,follow)["admit_order"],"after")

    def test_pairing_and_progress(self):
        def load(trial,slots):
            return json.loads((SOURCE/name(trial,f"slots{slots}",6.)).read_text(encoding="utf8"))
        first=load(1,4)
        identity={}
        timed_batch(first,None,identity,4,prefix_limit=4096)
        second=load(2,8)
        timed_batch(second,None,identity,8,prefix_limit=4096)
        with self.assertRaisesRegex(ValueError,"batch width"):
            timed_batch(second,None,identity,4,prefix_limit=4096)
        changed=deepcopy(second)
        for s in changed["samples"]:
            if s["session"]==0:
                s["id"]="different history"
        with self.assertRaisesRegex(ValueError,"unpaired"):
            timed_batch(changed,None,identity,8,prefix_limit=4096)
        changed=deepcopy(first)
        changed["samples"][0]["timing_v1"]["prefill_rounds"]-=1
        with self.assertRaisesRegex(ValueError,"chunk count"):
            timed_batch(changed,None,identity,4,prefix_limit=4096)
        changed=deepcopy(first)
        changed["counters"]["steps"]=1
        with self.assertRaisesRegex(ValueError,"batch width"):
            timed_batch(changed,None,identity,4,prefix_limit=4096)

    def test_tail_tie_break(self):
        tied=[dict(ttft_ms=200.,trial=t,index=i) for t in (2,1) for i in range(47,-1,-1)]
        self.assertEqual([(r["trial"],r["index"]) for r in slowest(tied)],[(1,i) for i in range(5)])

    def test_summary(self):
        rows,conditions=report.read(SOURCE)
        self.assertEqual(len(rows),288)
        self.assertEqual(len(conditions),6)
        for c in conditions:
            self.assertTrue(1<=c["mean_active"]<=c["slots"])
        stats=list(report.summarize(rows))
        self.assertEqual(len(stats),9)
        for stat in stats:
            trial,n=stat["trial"],stat["slots"]
            trials=(1,2) if trial=="all" else (trial,)
            group=[r for r in rows if r["slots"]==n and r["trial"] in trials]
            self.assertEqual(stat["n"],48*len(trials))
            self.assertEqual(stat["followups"],24*len(trials))
            self.assertEqual(stat["followups"],stat["admitted_before"]+stat["admitted_after"]+
                             stat["order_uncertain"])
            self.assertLessEqual(stat["overlap_hits"],stat["hits"])
            self.assertEqual(stat["slow_n"],5 if trial=="all" else 3)
            self.assertEqual(stat["input_evaluated"]+stat["reused"],sum(r["prompt"] for r in group))
            rank=(len(group)*95+99)//100
            self.assertEqual(stat["ttft_p95_ms"],sorted(r["ttft_ms"] for r in group)[rank-1])
            met=sum(r["ttft_ms"]<=500 and r["tpot_ms"]<=25 for r in group)
            self.assertEqual(stat["met"],met)
            self.assertEqual(met+stat["late_first"]+stat["late_decode"]-stat["both_late"],len(group))
            ms=0
            for t in trials:
                batch=[r for r in group if r["trial"]==t]
                ms+=max(r["sent_ms"]+r["e2e_ms"] for r in batch)-min(r["sent_ms"] for r in batch)
            self.assertAlmostEqual(stat["goodput"],1000*met/ms)
            self.assertAlmostEqual(stat["tokens_s"],1000*sum(r["output"] for r in group)/ms)

    def test_archive(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)
            report.render(report.read(SOURCE),out)
            for file in ("requests.csv","summary.csv","conditions.csv","index.html"):
                self.assertEqual((out/file).read_text(encoding="utf8"),(SOURCE/file).read_text(encoding="utf8"),file)


if __name__=="__main__":
    unittest.main()
