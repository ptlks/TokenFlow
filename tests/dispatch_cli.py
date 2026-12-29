"""Black-box replay checks. Input numbers are hand-calculated, not server output."""
import csv
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

binary = sys.argv[1]
opening = """TF1 100 1 4 2000 20
A 1 0 0 1 2 30 0 18 12 0 0
T 0 1 1 0
"""
short = opening + """A 2 1 2 1 1 12 31 18 12 1 1 30 1 1 0
T 3 1 1 0
F 1 10 2
T 11 1 2 0
F 2 16 1
Z 2 0 0
"""
bypass = opening + """A 2 1 2 1 1 100 9 18 12 1 1 8 1 1 0
A 3 2 2.1 1 1 20 8.1 18 12 1 1 8 1 1 1 2 0
T 3 1 1 0
F 1 9 2
T 10 1 3 0
F 3 22 1
T 22 0
Z 2 1 0
"""
unknown = opening + """A 2 1 2 1 1 100 9 18 12 1 1 8 1 1 0
A 3 2 2.1 1 1 120 108.1 18 12 1 1 8 1 1 1 2 0
A 4 2.2 2.2 1 1 20 8 18 12 1 1 8 1 1 2 2 0 3 0
T 3 1 1 0
F 1 9 2
T 10 1 4 0
F 4 22 1
T 22 0
Z 2 2 0
"""


def replay(source, expected=None):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"test.trace"
        path.write_text(source,encoding="ascii")
        run = subprocess.run([binary,str(path)],capture_output=True,text=True)
    if expected:
        assert run.returncode and expected in run.stderr and not run.stdout, run
        return
    assert not run.returncode,run.stderr
    return list(csv.DictReader(io.StringIO(run.stdout)))


a,b = replay(short)
assert [float(b[k]) for k in ("point_ms","active_steps_ms","active_release_ms","known_service_ms",
                             "no_future_ms","actual_ms")]==[31,13,9,9,10,10]
a,b,c = replay(bypass)
assert float(b["no_future_ms"])==9 and float(b["actual_ms"])==21
assert b["expired"]==b["skips"]=="1" and c["expired"]=="0"
a,b,c,d = replay(unknown)
assert c["no_future_ms"]=="" and c["unserved_ahead"]=="1"
assert float(d["no_future_ms"])<20
for source,reason in [
        (short.replace(" 31 18"," 32 18"), "forecast mismatch"),
        (short.replace("30 1 1 0","30 1 0 0"), "progress mismatch"),
        (short.replace("T 11 1 2","T 11 1 7"), "dispatch order"),
        (short.replace("F 1 10 2","F 1 10 1"), "decode rounds"),
        (bypass.replace("1 1 1 2 0","1 1 1 2 3"), "waiting order"),
        (short.split("Z")[0],"incomplete"),
        (short+"T 17 0\n","after trailer"),
        (short.replace("Z 2 0 0","Z 2 0 1"),"cancellation")]:
    replay(source,reason)
print("release costs, bypass, missing durations and corrupted records checked")
