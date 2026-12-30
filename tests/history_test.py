"""Test matched Poisson schedules, admission failures and throughput denominators."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import history_load as load
import history_report as report
import prefix_report


def synthetic(arm):
    rows=[]
    on=arm!="off"
    ref=list(load.schedule(1,2.5))
    for i,(session,turns,n,at) in enumerate(ref):
        r=dict(id=str(session),lang="en",index=i,session=session,turns=turns,group=n,
               lag_ms=.1,at_ms=at*1000,e2e_ms=200.)
        if i==0:
            r.update(status=429,reason="queue_full")
        else:
            r.update(status=200,ok=True,ttft_ms=110.,wait_ms=5.,service_ms=190.,tpot_ms=11.,
                     output_sha256="0"*64,prompt=400 if turns==3 else 700,tokens=5,finish="stop")
            if on:
                r["reused_prompt_tokens"]=384 if turns==5 and session!=ref[0][0] else 0
        rows.append(r)
    reused=384*23 if on else 0
    c=dict(completed=47,rejected=1,queue_full=1,cancelled=0,write_overflows=0,prefix_fallbacks=0,
           tokens=47*5,decode_tokens=47*5,reused_prompt_tokens=reused,prefill_tokens=23*400+24*700-reused,
           prefix_hits=23 if on else 0,prefix_lookups=47 if on else 0)
    return dict(trial=1,rate=2.5,arm=arm,samples=rows,counters=c,final_idle=700 if on else 0,peak_reserved=720)


class Load(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(load.PLAN)),12)
        for trial in (1,2):
            a,b=[list(load.schedule(trial,rate)) for rate in load.RATES]
            self.assertEqual(len(a),load.WIDTH)
            self.assertEqual(Counter((s,t) for s,t,_,_ in a),
                             Counter((s,t) for s in range(24) for t in (3,5)))
            for x,y in zip(a,b,strict=True):
                self.assertEqual(x[:3],y[:3])
                self.assertAlmostEqual(x[3]*load.RATES[0],y[3]*load.RATES[1])

    def test_denominator(self):
        b=synthetic("pool4")
        rows=report.audit(b)
        self.assertEqual(len(rows),48)
        self.assertEqual(sum(r["met"] for r in rows),47)
        self.assertAlmostEqual(report.duration(rows),(rows[-1]["sent_ms"]-rows[0]["sent_ms"]+200)/1000)
        for key,bad in (("turns",99),("at_ms",15.),("session",55),("reused_prompt_tokens",72)):
            changed=deepcopy(b)
            changed["samples"][2][key]=bad
            with self.assertRaises(ValueError):
                report.audit(changed)
        b["samples"][2]["ttft_ms"]=load.TARGET_TTFT+1
        b["samples"][2]["e2e_ms"]=950
        b["samples"][4]["tpot_ms"]=load.TARGET_TPOT+.1
        self.assertEqual(sum(r["met"] for r in report.audit(b)),45)
        b["counters"]["prefill_tokens"]+=1
        with self.assertRaises(ValueError):
            report.audit(b)

    def test_reports(self):
        for name,module,files in (
                ("alignment",prefix_report,("paired.csv","conditions.csv","summary.csv")),
                ("history",report,("requests.csv","conditions.csv","summary.csv","sessions.csv","control.csv","index.html"))):
            with self.subTest(name=name),TemporaryDirectory() as tmp:
                source=ROOT/"results"/name
                out=Path(tmp)
                rows=module.render(module.read(source),out)
                self.assertEqual(len(rows),8 if name=="alignment" else 18)
                for file in files:
                    self.assertEqual((out/file).read_text(encoding="utf8"),
                                     (source/file).read_text(encoding="utf8"),file)

if __name__=="__main__":
    unittest.main()
