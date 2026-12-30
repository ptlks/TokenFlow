"""Check phase reconciliation and reproduce diagnostics without a GPU."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import timing_report as report


def sample():
    timing=dict(inbox_ms=20.,tokenize_ms=1.,queue_ms=99.,first_text_service_ms=80.,
                first_text_server_ms=200.,model_batch_ms=250.,first_text_model_batch_ms=65.,
                prefill_tokens=100,decode_tokens=20,prefill_rounds=2,decode_rounds=20,
                first_text_rounds=2)
    return dict(ok=True,status=200,prompt=164,reused_prompt_tokens=64,tokens=20,finish="stop",
                wait_ms=120.,ttft_ms=201.,service_ms=350.,timing_v1=timing)


class Timing(unittest.TestCase):
    def test_reconcile(self):
        r=sample()
        a=report.phases(r)
        self.assertEqual(a["client_extra_ms"],1)
        for key,value in (("queue_ms",98.),("inbox_ms",21.),("prefill_tokens",101),
                          ("decode_tokens",19),("first_text_rounds",23),("first_text_rounds",1),
                          ("model_batch_ms",351.),("prefill_rounds",True),
                          ("first_text_model_batch_ms",81.),("first_text_rounds",1.5),
                          ("first_text_server_ms",203.),("tokenize_ms",float("nan"))):
            bad=deepcopy(r)
            bad["timing_v1"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                report.phases(bad)
        changed=deepcopy(r)
        changed["finish"]="length"
        changed["timing_v1"]["decode_tokens"]-=1
        changed["timing_v1"]["decode_rounds"]-=1
        report.phases(changed)
        del changed["timing_v1"]["first_text_service_ms"]
        with self.assertRaises(ValueError):
            report.phases(changed)

    def test_tail_selects_whole_requests(self):
        rows=[]
        for trial in (1,2):
            for rate in report.RATES:
                for arm in ("off","pool8"):
                    for i in range(48):
                        # Alternating slow inbox and slow queue. The two phase
                        # P95s cannot be added to obtain total first-text P95.
                        rows.append(dict(trial=trial,rate=rate,arm=arm,index=i,ttft_ms=10.+i,
                            reused=0,inbox_ms=i if i%2 else 0,queue_ms=0 if i%2 else i,
                            tokenize_ms=1.,first_text_service_ms=9.,client_extra_ms=0.,
                            first_text_model_batch_ms=7.))
        stats=list(report.summarize(rows))
        self.assertEqual(len(stats),24)
        for r in stats:
            self.assertAlmostEqual(r["first_text_server_mean_ms"],r["ttft_mean_ms"])
            if r["selection"]=="slowest_5pct":
                self.assertEqual(r["n"],5 if r["trial"]=="all" else 3)
            else:
                self.assertEqual(r["n"],96 if r["trial"]=="all" else 48)

    def test_archive(self):
        src=ROOT/"results/timing"
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            data=report.read(src)
            self.assertEqual(len(data[0]),384)
            stats=report.render(data,out)
            self.assertEqual(len(stats),24)
            for name in ("summary.csv","requests.csv","conditions.csv","index.html"):
                self.assertEqual((src/name).read_text(encoding="utf8"),
                                 (out/name).read_text(encoding="utf8"),name)


if __name__=="__main__":
    unittest.main()
