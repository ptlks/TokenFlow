"""Scope, input integrity and counterfactual checks for the scenario report."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from scenario_report import (audit, conditions, load, matched_control, outcomes, render,
                             repeat_table, strata, validate, validate_sample)
from scenarios import DRAWS, QUORUM, SIZE, TARGET


class ScenarioReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT/"results/scenarios"
        cls.data = load(cls.folder/"scenarios.jsonl")

    def test_holdout_and_order(self):
        rows = self.data[0]["samples"]
        ids = {s["id"] for s in rows}
        self.assertEqual(len(ids),SIZE)
        self.assertEqual(Counter((s["lang"],s["limit"]) for s in rows),
                         {(lang,cap):n for lang,n in (("zh",6),("en",18)) for cap in (32,96,256)})
        for rel in ["dialogue/oasst-fcfs.jsonl","mixed/mixed.jsonl","admission/shadow.jsonl",
                    "admission/checkpoint.jsonl"]:
            for batch in (ROOT/"results"/rel).read_text(encoding="utf8").splitlines():
                self.assertTrue(ids.isdisjoint(s["id"] for s in json.loads(batch)["samples"]))
        broken = deepcopy(self.data)
        broken[-1]["samples"][0]["id"]=rows[0]["id"]
        with self.assertRaisesRegex(ValueError,"unexpected test questions"):
            validate(broken)
        with self.assertRaisesRegex(ValueError,"reordered"):
            validate(self.data[::-1])

    def test_quorum_boundary_and_missing(self):
        rows = [
            dict(predicted_wait_ms=TARGET-1,expired_draws=DRAWS,reason="queue_expired"),
            dict(predicted_wait_ms=TARGET,expired_draws=QUORUM,reason="queue_expired"),
            dict(predicted_wait_ms=TARGET,expired_draws=QUORUM-1,ttft_ms=TARGET),
            dict(predicted_wait_ms=TARGET,expired_draws=QUORUM,ttft_ms=TARGET+1),
            dict(reason="queue_full")]
        base = audit(rows,0)
        new = audit(rows,QUORUM)
        self.assertEqual((base["n"],base["missing"],base["fp"],base["timely_fp"]),(4,1,2,1))
        self.assertEqual((new["tp"],new["fp"],new["tn"],new["fn"],new["timely_fp"]),(1,1,1,1,0))
        self.assertAlmostEqual(matched_control(rows,QUORUM),2/3)
        self.assertEqual(matched_control(rows,0),1)
        self.assertEqual(matched_control([],QUORUM),0)
        rows[-1]["reason"]="queue_predicted"
        with self.assertRaisesRegex(ValueError,"early rejection"):
            audit(rows,QUORUM)

    def test_invalid_rejection_and_costs(self):
        early = dict(status=429,reason="queue_predicted",max_queue_ms=TARGET,
                     predicted_wait_ms=TARGET,wait_ms=1,e2e_ms=2,draws=DRAWS,
                     expired_draws=QUORUM,scenario_us=40)
        validate_sample(early,"consensus")
        for bad in [dict(expired_draws=QUORUM-1),dict(predicted_wait_ms=TARGET-1),
                    dict(expired_draws=33),dict(expired_draws=24.5),dict(draws=31),
                    dict(scenario_us=float("nan")),dict(scenario_us=-1),dict(ttft_ms=2)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_sample(early|bad,"consensus")
        with self.assertRaises(ValueError):
            validate_sample(early,"risk-shadow")

    def test_invariants(self):
        shadow = [b for b in self.data if b["mode"]=="risk-shadow"]
        scores = strata(shadow)
        self.assertAlmostEqual(scores[-1]["random_expected_tp"],sum(
            matched_control(b["samples"],QUORUM) for b in shadow))
        for base,new in zip(scores[::2],scores[1::2],strict=True):
            self.assertEqual(base["n"],new["n"])
            self.assertEqual(base["tp"]+base["fn"],new["tp"]+new["fn"])
            self.assertLessEqual(new["fp"],base["fp"])
            self.assertGreaterEqual(new["fn"],base["fn"])
            self.assertLessEqual(new["timely_fp"],new["fp"])
        for r in outcomes(self.data):
            self.assertEqual(r["on_time"]+r["late"]+r["rejected"],r["sent"])
            self.assertEqual(r["sent"],SIZE*(2 if r["trial"]=="all" else 1))
            if r["mode"]=="predict":
                self.assertEqual(r["sampled"],0)
            if r["mode"]=="risk-shadow":
                self.assertEqual(r["queue_predicted"],0)

    def test_device_shift_is_flagged_without_discarding_runs(self):
        data = deepcopy(self.data)
        for b,mem in zip(data,[None,"2100","2612","2613","N/A","1300"],strict=True):
            b["gpu"] = {"memory.used":mem} if mem is not None else None
        rows = conditions(data)
        self.assertEqual([r["inspect"] for r in rows],[None,False,False,True,None,True])

    def test_validation_and_artifacts(self):
        for key in ("queue_predicted","queue_expired","queue_full"):
            bad = deepcopy(self.data)
            bad[0]["counts"][key]+=1
            with self.assertRaisesRegex(ValueError,"rejection counts"):
                validate(bad)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            repeat = self.folder/"repeat.jsonl"
            render(self.data,out,repeat_path=repeat)
            for f in ("previous.csv","paired.csv","outcomes.csv","conditions.csv","repeat.csv","index.html"):
                self.assertEqual((out/f).read_text(encoding="utf8"),(self.folder/f).read_text(encoding="utf8"))
            page = (out/"index.html").read_text(encoding="utf8")
            self.assertNotIn("/*DATA*/",page)
            self.assertNotIn(self.data[0]["samples"][0]["id"],page)

    def test_repeat_kept_separate_and_same_binary(self):
        before = outcomes(self.data)
        rows = repeat_table(self.data,self.folder/"repeat.jsonl")
        self.assertEqual(before,outcomes(self.data))
        self.assertEqual(rows[0]["delta_mib"],conditions(self.data)[-1]["delta_mib"])
        self.assertEqual([(r["run"],r["quorum"]) for r in rows],
                         [("original",0),("original",24),("repeat",0),("repeat",24)])
        with tempfile.TemporaryDirectory() as tmp:
            bad = deepcopy(self.data[-1])
            bad["config"]["tokenflow"]="0"*64
            path = Path(tmp)/"bad.jsonl"
            path.write_text(json.dumps(bad),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"settings"):
                repeat_table(self.data,path)


if __name__=="__main__":
    unittest.main()
