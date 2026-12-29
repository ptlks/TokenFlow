"""Re-evaluate queued jobs at half the wait budget on a separate prompt slice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
from statistics import mean

from admission import TARGET, fingerprint
from admission_report import audit
from arrival import N, schedule
from arrival_report import reference, validate
from compare import instance,metrics
from dialogue import burst,select
from mixed import SEED,WIDTH,budgets
from mixed_report import write_csv
from serving import device

SIZE = 2*WIDTH
RATE = 6.0


def run(path):
    tmp = path.with_suffix(".jsonl.part")
    if path.exists() or tmp.exists():
        raise FileExistsError("choose a new output name")
    warm, test = select(Path(".local/oasst.gz"),holdout_seed=SEED)
    random.Random(SEED+2).shuffle(warm)
    warm_caps,*groups = budgets()
    caps = [cap for group in groups for cap in group][N:N+SIZE]
    items = list(zip(test[N:N+SIZE],caps,strict=True))
    cfg = fingerprint()
    with tmp.open("x",encoding="utf8",newline="\n") as out:
        for trial in (1,2):
            order = items if trial==1 else items[::-1]
            rows,limits = zip(*order)
            with instance("adaptive",max_queue_ms=TARGET,admission="shadow"), ThreadPoolExecutor(SIZE) as pool:
                m = metrics()
                if m["admission"]!="shadow" or m["max_queue_ms"]!=TARGET or m["policy"]!="adaptive":
                    raise RuntimeError("unexpected server")
                for i in range(0,WIDTH,4):
                    b = burst(pool,warm[i:i+4],i,warm_caps[i:i+4],5)
                    if not all(s.get("ok") for s in b["samples"]):
                        raise RuntimeError("warm-up failed")
                gpu = device()
                result = schedule(pool,rows,limits,RATE)
                b = dict(config=cfg,trial=trial,rate=RATE,mode="shadow",max_queue_ms=TARGET,
                         policy="adaptive",gpu=gpu,**result)
                print(json.dumps(b,allow_nan=False,separators=(",",":")),file=out,flush=True)
                print(trial,b["counts"],"reviews",sum("review_at_ms" in r for r in b["samples"]),flush=True)
    load(tmp)
    tmp.rename(path)


def load(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    ref = reference(N,SIZE)
    if len(ref)!=SIZE or [b["trial"] for b in records]!=[1,2]:
        raise ValueError("missing test slice or trial")
    if records[0]["config"]!=records[1]["config"]:
        raise ValueError("configuration changed")
    for i,b in enumerate(records):
        validate([b],ref if i==0 else ref[::-1],[(RATE,"adaptive")])
        if any((b["gpu"] or {}).get(k)!=(records[0]["gpu"] or {}).get(k)
               for k in ("name","driver_version")):
            raise ValueError("checkpoint device changed")
        if b["mode"]!="shadow" or b["max_queue_ms"]!=TARGET:
            raise ValueError("unexpected admission mode")
        counts = b["counts"]
        if counts["queue_predicted"] or counts["queue_full"] or counts["queue_expired"]!=counts["rejected"]:
            raise ValueError("benchmark requires expiration-only decisions")
        for r in b["samples"]:
            if not math.isfinite(r["predicted_wait_ms"]) or r["predicted_wait_ms"]<0:
                raise ValueError("invalid first estimate")
            expired = r["status"]==429
            if ("error" in r or r.get("reason") != ("queue_expired" if expired else None)
                    or (expired and r.get("max_queue_ms")!=TARGET)):
                raise ValueError("invalid rejection type")
            if not 0<=r["wait_ms"]<=r["e2e_ms"] or (r["wait_ms"]>=TARGET)!=(r["status"]==429):
                raise ValueError("incorrect expiration")
            if ("reviewed_wait_ms" in r)!=("review_at_ms" in r):
                raise ValueError("partial checkpoint")
            if "review_at_ms" in r:
                at = r["review_at_ms"]
                if not (TARGET/2<=at<TARGET and at<=r["wait_ms"] and
                        at<=r["reviewed_wait_ms"] and math.isfinite(r["reviewed_wait_ms"])):
                    raise ValueError("invalid checkpoint clock")
        if not any("review_at_ms" in r for r in b["samples"]):
            raise ValueError("no checkpoint records, check server build and load")
    return records


def paired(rows):
    # Compare both forecasts on exactly the same set of jobs, never
    # treating jobs already served before 1s as successful second guesses.
    pairs = [s for s in rows if "review_at_ms" in s]
    if not pairs:
        raise ValueError("no matched estimates")
    common = dict(total=len(rows), mean_review_ms=mean(s["review_at_ms"] for s in pairs))
    second = [dict(s,predicted_wait_ms=s["reviewed_wait_ms"]) for s in pairs]
    def wrong(s):
        return (s["predicted_wait_ms"]>=TARGET) != (s.get("reason")=="queue_expired")
    # Pair by the original row, not the position of the prompt in another trial.
    changes = [(wrong(a),wrong(b)) for a,b in zip(pairs,second,strict=True)]
    return [dict(at="arrival",**common,**audit(pairs,TARGET),corrected=None,regressed=None),
            dict(at="halfway",**common,**audit(second,TARGET),
                 corrected=changes.count((True,False)),regressed=changes.count((False,True)))]


def table(records):
    return [dict(trial=trial,**r) for trial in (1,2,"all")
            for r in paired([s for b in records if trial in ("all",b["trial"]) for s in b["samples"]])]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--run",action="store_true",help="collect fresh GPU records first")
    parser.add_argument("--csv",type=Path,required=True)
    args = parser.parse_args()
    if args.run:
        args.source.parent.mkdir(parents=True,exist_ok=True)
        run(args.source)
    results = table(load(args.source))
    args.csv.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.csv,results)
    for row in results[-2:]:
        print("{at}, n={n}, TP={tp} FP={fp} FN={fn} TN={tn}".format(**row))
    print("second forecast: {corrected} corrected, {regressed} newly wrong".format(**results[-1]))
