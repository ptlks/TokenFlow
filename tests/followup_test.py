"""Check the client dependency and charge any deferral to the original clock."""
from concurrent.futures import Future
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import followup_report as report
import history_load


class Followup(unittest.TestCase):
    def test_target_is_preserved(self):
        prior=Future()
        with patch.object(history_load,"request") as send:
            prior.set_result({"ok":True})
            history_load._send_after(prior,"prompt",1,30.,24,cache_key="key")
            send.assert_called_once_with("prompt",1,30.,24,cache_key="key")
            failed=Future()
            failed.set_result({"ok":False})
            with self.assertRaises(RuntimeError):
                history_load._send_after(failed,"prompt",1,31.,24)
            self.assertEqual(send.call_count,1)

    def test_original_clock(self):
        first=dict(sent_ms=50.,e2e_ms=1250.)
        row=dict(arm="serial",planned_ms=200.,lag_ms=1100.5,ttft_ms=100.,e2e_ms=250.,
                 met=1,tpot_ms=15.)
        report.account(row,first)
        self.assertEqual(row["held_ms"],1100.)
        self.assertEqual(row["send_overhead_ms"],.5)
        self.assertEqual(row["planned_ttft_ms"],1200.5)
        self.assertEqual(row["planned_e2e_ms"],1350.5)
        self.assertEqual(row["planned_met"],0)
        with self.assertRaisesRegex(ValueError,"client delay"):
            report.account(dict(row,lag_ms=1099.),first)
        with self.assertRaisesRegex(ValueError,"client delay"):
            report.account(dict(row,arm="open"),first)

    def test_archive(self):
        src=ROOT/"results/followup"
        data=report.read(src)
        rows,conditions,pairs=data
        self.assertEqual((len(rows),len(conditions),len(pairs)),(192,4,96))
        self.assertTrue(all(not r["overlap"] for r in rows if r["arm"]=="serial"))
        for r in pairs:
            self.assertAlmostEqual(r["saved_ms"],r["open_lag_ms"]+r["open_ttft_ms"]-
                                    r["serial_lag_ms"]-r["serial_ttft_ms"])
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            stats=report.render(data,out)
            self.assertEqual(len(stats),18)
            for s in stats:
                if s["scope"]!="all":
                    continue
                group=[r for r in rows if r["arm"]==s["arm"] and s["trial"] in ("all",r["trial"])]
                elapsed=sum(max(r["sent_ms"]+r["e2e_ms"] for r in group if r["trial"]==t)
                            for t in {r["trial"] for r in group})
                met=sum(r["sent_ms"]+r["ttft_ms"]-r["planned_ms"]<=500 and
                        r["tpot_ms"]<=25 for r in group)
                self.assertEqual(s["planned_met"],met)
                self.assertAlmostEqual(s["goodput"],met*1000/elapsed)
            for file in ("requests.csv","conditions.csv","paired.csv","summary.csv","index.html"):
                self.assertEqual((src/file).read_text(encoding="utf8"),(out/file).read_text(encoding="utf8"),file)


if __name__=="__main__":
    unittest.main()
