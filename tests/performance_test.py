"""Reproduce the reports without a model or Matplotlib."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import kv_audit
import kv_report
import prefill_report
import slot_report


class Performance(unittest.TestCase):
    def check_report(self, name, module, paths):
        source=ROOT/"results"/name
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            module.render(module.read(source),out)
            for filename in paths:
                self.assertEqual((source/filename).read_text(encoding="utf8"),
                                 (out/filename).read_text(encoding="utf8"),filename)

    def test_slot_report(self):
        self.check_report("profile",slot_report,("summary.csv","conditions.csv","index.html"))

    def test_prefill(self):
        self.check_report("prefill",prefill_report,("summary.csv","streams.csv","intervals.csv",
                                                  "conditions.csv","bursts.csv","paired.csv","index.html"))

    def test_pairing_uses_schedule_not_run_order(self):
        points=[]
        for trial,mode in prefill_report.PLAN:
            for rep in range(prefill_report.REPEAT):
                for i in range(len(prefill_report.INJECTIONS)):
                    wait=dict(whole=50,fixed=12,shared=15)[mode]+i
                    points.append(dict(trial=trial,rep=rep+1,injection=i+1,
                                       mode=mode,pause=wait,latency=100-wait))
        pair=prefill_report.paired_bursts
        rows=list(pair(points[::-1]))
        self.assertEqual(len(rows),18)
        self.assertEqual((rows[0]["trial"],rows[0]["episode"],rows[0]["injection"]),(1,1,1))
        # Preserve a regression in either direction.
        self.assertEqual((rows[-1]["pause_saved_ms"],rows[-1]["extra_wait_ms"]),(-3,-3))
        for broken in (points[1:],points+points[:1],[p for p in points if p["injection"]!=2]):
            with self.assertRaises(ValueError):
                list(pair(broken))

    def test_incomplete_burst_window(self):
        gaps,streams,_=prefill_report.read(ROOT/"results/prefill")
        # Ending after the third arrival but before its 1.2 s window is not enough.
        cut=[g for g in gaps if g["stream"]!=2 or g["end_ms"]<3900]
        with self.assertRaisesRegex(ValueError,"background ended"):
            list(prefill_report.interruptions(cut,streams))
        streams[4]["sent_ms"]=streams[2]["sent_ms"]+1000
        with self.assertRaisesRegex(ValueError,"overlapping burst"):
            list(prefill_report.interruptions(gaps,streams))

    def test_invalid_profile(self):
        frame="P1 4 8 512\nR 1 4 4 0 4 280 100 2 0 0 0 14 .5 11\nZ 1 264 0\n"
        row,=slot_report.events(frame,4)
        self.assertEqual(row["ms"],14.5)
        for damaged in (frame.replace("0 4 280","0 3 280"),frame.replace("280 100","80 100"),
                        frame.replace("14 .5","-14 .5"),frame.replace("Z 1","Z 2")):
            with self.assertRaises(ValueError):
                list(slot_report.events(damaged,4))
        wide=frame.replace("P1 4 8 512","P3 4 4 8192 2048 shared 64").replace("0 4 280","62 3 280")
        with self.assertRaises(ValueError):
            list(slot_report.events(wide,4,engine_slots=4,batch=8192,budget=64,arm="shared"))

    def test_isolated_prompt_peaks(self):
        a,b=[kv_audit.trajectory(dict(prompt=20,limit=k)) for k in (32,256)]
        self.assertEqual(kv_audit.peak([a,b]),276)
        self.assertEqual(kv_audit.peak([b[156:],b]),396)
        self.assertEqual(kv_audit.trajectory(dict(prompt=129,limit=2)),(64,128,130,131))

    def test_held_out_ids(self):
        seen=set()
        for path in (ROOT/"results").glob("*/*.jsonl"):
            if path.parent.name in ("sweep","peak"):
                continue
            for line in path.read_text(encoding="utf8").splitlines():
                data=json.loads(line)
                if isinstance(data,dict):
                    seen.update(r["id"] for r in data.get("samples",[]) if "id" in r)
        for name,plan in [("sweep",kv_report.SWEEP),("peak",kv_report.PEAK)]:
            done=set()
            for trial,variant,_,_ in plan:
                if trial in done:
                    continue
                data=json.loads((ROOT/"results"/name/f"{trial}-{variant}.jsonl").read_text(encoding="utf8"))
                ids={s["id"] for s in data["samples"]}
                self.assertEqual(len(ids),72)
                self.assertFalse(ids & seen)
                seen.update(ids)
                done.add(trial)


if __name__=="__main__":
    unittest.main()
