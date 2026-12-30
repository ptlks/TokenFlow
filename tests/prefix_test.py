"""Offline consistency of client, engine counters and archived prefix results."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import prefix_report as report


class Prefix(unittest.TestCase):
    def test_counters(self):
        row=dict(stage="repeat",index=0,ok=True,status=200,lang="en",id="abc",tokens=1,finish="stop",
                 ttft_ms=1.,e2e_ms=2.,wait_ms=.1,service_ms=1.8,output_sha256="a"*64,
                 prompt=600,reused_prompt_tokens=599,idle=600,
                 counters=dict(completed=1,cancelled=0,rejected=0,write_overflows=0,prefix_fallbacks=0,
                               prefix_hits=1,prefix_lookups=1,prefill_tokens=1,decode_tokens=1,
                               reused_prompt_tokens=599))
        report.checked(row,row,0,"repeat",True)
        for key,value in (("prefill_tokens",2),("prefix_lookups",0),("prefix_hits",0),
                          ("reused_prompt_tokens",598),("prefix_fallbacks",1),("decode_tokens",0)):
            bad=deepcopy(row)
            bad["counters"][key]=value
            with self.assertRaises(ValueError):
                report.checked(bad,row,0,"repeat",True)
        for bad in (dict(row,idle=2049),dict(row,idle=0),dict(row,reused_prompt_tokens=600),
                    dict(row,ttft_ms=float("nan")),dict(row,stage="other")):
            with self.assertRaises(ValueError):
                report.checked(bad,row,0,bad["stage"],True)

    def test_reproduce(self):
        source=ROOT/"results/prefix"
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            data=report.read(source)
            self.assertEqual(len(data[0]),96)
            self.assertEqual(len(report.render(data,out)),4)
            for name in ("summary.csv","paired.csv","conditions.csv"):
                self.assertEqual((source/name).read_text(encoding="utf8"),
                                 (out/name).read_text(encoding="utf8"),name)


if __name__=="__main__":
    unittest.main()
