"""Validate replay decisions independently of the scheduler implementation."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else ROOT / "build/replay"


def replay(*args):
    result = subprocess.run([PROGRAM, *args], cwd=ROOT, timeout=10, capture_output=True,
                            text=True, check=True)
    return list(csv.DictReader(result.stdout.splitlines()))


class Decisions(unittest.TestCase):
    def test_ready_request_gets_its_next_turn(self):
        args = ("traces/turn.tsv","--slots","2","--capacity","100","--detail","--policy")
        old = replay(*args,"adaptive")
        new = replay(*args,"adaptive-turn")
        strict = replay(*args,"adaptive","--skip-limit","1")
        self.assertEqual([r["id"] for r in old[:3]],["1","4","5"])
        self.assertEqual([r["id"] for r in new[:3]],["1","4","3"])
        self.assertEqual(new[2]["start"],"3")
        self.assertEqual(strict[2]["start"],"20")

    def test_backfill(self):
        for limit in (0, 1, 2, 4, 8):
            args = ("traces/skips.tsv", "--policy", "bounded", "--skip-limit", str(limit))
            details = replay(*args, "--detail")
            summary, = replay(*args)
            self.assertEqual(len(details), 11)
            self.assertEqual(len({r["id"] for r in details}), 11)
            no2, = [r for r in details if r["id"] == "2"]
            self.assertLessEqual(int(no2["skips"]), limit)
            self.assertEqual(int(summary["bypasses"]), sum(r["reason"]=="backfill" for r in details))
            self.assertEqual(sum(int(r["skips"]) for r in details), sum(int(r["passed"]) for r in details))
            self.assertAlmostEqual(sum(int(r["finish"])-int(r["arrival"]) for r in details)/11,
                                   float(summary["mean_ticks"]), places=4)
            for i, row in enumerate(details):
                live = [r for r in details[:i] if int(r["finish"]) > int(row["start"])]
                self.assertLess(len(live), 4)
                self.assertEqual(int(row["free_before"]), 8192-sum(int(r["reserve"]) for r in live))
                self.assertLessEqual(int(row["reserve"]), int(row["free_before"]))
            if limit:
                self.assertEqual(details[1]["head"], "2")
                self.assertEqual(details[1]["reason"], "backfill")

    def test_priority_and_barriers(self):
        args = ("traces/priority.tsv", "--policy", "adaptive", "--slots", "1", "--detail")
        rows = replay(*args, "--skip-limit", "1")
        self.assertEqual([r["id"] for r in rows], list("21345"))
        self.assertEqual(rows[0]["reason"], "priority")
        self.assertEqual(rows[1]["skips"], "1")
        self.assertEqual(rows[1]["wait"], "2")
        self.assertEqual(replay(*args, "--wait-limit", "0")[0]["id"], "1")
        self.assertEqual(replay(*args, "--skip-limit", "0")[0]["id"], "1")
        self.assertEqual(replay(*args, "--wait-limit", "2")[1]["id"], "1")

    def test_bad_input(self):
        for args in (("--policy","unknown"), ("--slots","0"), ("--skip-limit","-1"),
                     ("--capacity","100"), ("--slots","2x"), ("--bad","3"), ("--wait-limit",)):
            with self.assertRaises(subprocess.CalledProcessError):
                replay("traces/skips.tsv", *args)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"example.tsv"
            row = "1 1.25 20 20 1 1 1 1"
            file.write_text(row+" # valid comment\n",encoding="utf8")
            self.assertEqual(replay(file,"--policy","fcfs","--detail")[0]["start"], "2")
            for invalid in ("", "-"+row, row+" garbage", row+"\n"+row):
                file.write_text(invalid, encoding="utf8")
                with self.assertRaises(subprocess.CalledProcessError):
                    replay(file)


if __name__ == "__main__":
    unittest.main()
