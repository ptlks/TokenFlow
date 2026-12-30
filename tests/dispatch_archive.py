"""Rebuild the offline reports from the archived GPU scheduler events."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from trace_report import read,render
from blocking import analyze
import kv_report

binary = Path(sys.argv[1])
for folder in ("dispatch","turns","replications"):
    options = dict(turns=folder=="turns",repeats=folder=="replications")
    src = ROOT/"results"/folder
    jobs,records = read(src,binary,**options)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        render(jobs,records,out,**options)
        names = ["requests.csv","outcomes.csv","changes.csv","conditions.csv","index.html"]
        if folder!="dispatch":
            names.append("contrasts.csv")
        for name in names:
            if (src/name).read_text(encoding="utf8")!=(out/name).read_text(encoding="utf8"):
                raise ValueError("outdated report: "+folder+"/"+name)
    print(folder,len(jobs),"measured requests verified")

with TemporaryDirectory() as tmp:
    out = Path(tmp)
    analyze(ROOT/"results",binary,out)
    for name in ("summary.csv","expired.csv"):
        if (ROOT/"results/blocking"/name).read_bytes()!=(out/name).read_bytes():
            raise ValueError("outdated blocking report: "+name)

for peak, folder in ((False,"sweep"),(True,"peak")):
    src=ROOT/"results"/folder
    jobs,records=kv_report.read(src,binary,peak)
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        kv_report.render(jobs,records,out,peak)
        for name in ("requests.csv","summary.csv","paired.csv","conditions.csv","index.html"):
            if (src/name).read_text(encoding="utf8")!=(out/name).read_text(encoding="utf8"):
                raise ValueError("outdated report: "+folder+"/"+name)
    print(folder,len(jobs),"measured requests verified")
