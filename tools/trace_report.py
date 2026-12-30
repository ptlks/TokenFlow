"""Join client responses to audited scheduler events without storing question text."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

from admission_report import summarize
from kv_audit import audit as audit_kv
from arrival_report import validate as validate_arrivals
from mixed_report import rounded, write_csv
from scenario_report import conditions
from scenario_report import WORKLOAD,load as load_scenarios
from trace_collect import (BUDGETS, HOLDOUT, ORDER, PAIR, POLICIES, RATE, REPEAT_ORDER,
                           REPEAT_SEED, SIZE, TARGET, TURN_ORDER, TURN_SEED, WIDTH, digest)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("point_ms","active_steps_ms","active_release_ms","known_service_ms","no_future_ms")
TURN_WORKLOAD = "f6e4ee71d2b514a84fbf56d6417c1a4383c52e45a0fc34508877e03d8863bf44"
REPEATS = (
    "4a75296a836fbb146cd627e49a732191735a11db76dde5c9e9d1474e556d5178",
    "3dce13f3825451b9b67a6ac9b155939cd4e7b26a2ae1eb14fdbfdb9b05ecc108",
    "505f83aeb0ce8a3276f0450b8d5b164c58916d580b2c59862f94c30dd3cc5c4a",
    "e9765675ecd6b76c9a42cea920dbe1f24487719806947161e829060ea1089a03",
)


def questions():
    old = load_scenarios(ROOT/"results/scenarios/scenarios.jsonl")
    sizes = {r["id"]:r["prompt"] for b in old for r in b["samples"] if r["status"]==200}
    order = [(r["id"],r["lang"],r["limit"]) for r in old[0]["samples"]]
    if digest(order)!=WORKLOAD:
        raise ValueError("unexpected workload")
    return [(uid,lang,limit,sizes[uid]) for uid,lang,limit in order]


def replay(path,binary):
    proc = subprocess.run([str(binary.resolve()),str(path)],capture_output=True,text=True)
    if proc.returncode:
        raise ValueError(f"{path.name}: {proc.stderr.strip()}")
    output = {}
    for r in csv.DictReader(io.StringIO(proc.stdout)):
        row = {k:(None if v=="" else float(v) if k.endswith("_ms") else int(v)) for k,v in r.items()}
        if row["trace_id"] in output:
            raise ValueError("repeated trace ID")
        output[row["trace_id"]] = row
    return output


def match(b,log,rows):
    # Establish ordering from the actual batch, including simultaneous starts.
    starts, headroom = {}, {}
    events = log.splitlines()
    budget = b["config"]["budget"]
    skip_limit = 1 if b["policy"]=="adaptive-one" else 4
    elastic = b["policy"]=="adaptive-peak"
    protected = int(elastic or b["policy"]=="adaptive-turn")
    expected = f"TF2 {budget} 4 {skip_limit} 2000 2000 {protected}"
    if elastic:
        expected = f"TF3 {budget} 4 4 2000 2000 1 64"
    if events[0]!=expected and not (b["policy"]=="adaptive" and events[0]==f"TF1 {budget} 4 4 2000 2000"):
        raise ValueError("unexpected trace settings")
    if elastic:
        displaced,_,_ = audit_kv(log,rows,budget)
    for event in events:
        if not event.startswith("T "):
            continue
        fields = event.split()
        free = budget
        for i,uid in enumerate(map(int,fields[3::2])):
            starts.setdefault(uid,(float(fields[1]),i))
            size = rows[uid]["prompt"]+rows[uid]["limit"]
            headroom.setdefault(uid,(free,free-size,i==3))
            free -= size
    ids = {s["trace_id"]:s["index"]+1 for s in b["samples"]}
    if set(rows)!=set(range(1,WIDTH+SIZE+1)) or set(ids)!=set(range(WIDTH+1,WIDTH+SIZE+1)):
        raise ValueError("incomplete warm-up or measured IDs")
    def check(x,y):
        if not math.isclose(x,y,abs_tol=.00001,rel_tol=0):
            raise ValueError("HTTP and dispatch clocks disagree")
    joined = []
    for s in b["samples"]:
        uid = s["trace_id"]
        row = rows[uid]
        check(row["point_ms"],s["predicted_wait_ms"])
        check(row["actual_ms"],s["wait_ms"])
        if (s["status"]==429)!=bool(row["expired"]) or s["limit"]!=row["limit"]:
            raise ValueError("dispatch outcome mismatch")
        if row["expired"]:
            if s.get("reason")!="queue_expired" or s["wait_ms"]<TARGET or uid in starts:
                raise ValueError("unexpected rejection")
            end = (row["arrival_ms"]+row["actual_ms"]-.00001,-1)
        else:
            if (s["tokens"]+(s["finish"]=="stop")!=row["sampled"] or
                    s["skips"]!=row["skips"] or s["prompt"]!=row["prompt"]):
                raise ValueError("token or skip count mismatch")
            check(row["service_ms"],s["service_ms"])
            end = starts[uid]
        passed = [k for k,v in starts.items() if k>uid and v<end]
        overtakers = [ids[k] for k in passed]
        size = row["prompt"]+row["limit"]
        if elastic:
            lost = [ids[k] for k in passed if displaced(uid,k)]
        else:
            lost = [ids[k] for k in passed if headroom[k][0]>=size and
                    (headroom[k][1]<size or headroom[k][2])]
        if len(overtakers)!=row["skips"]:
            raise ValueError("bypass count disagrees with event order")
        if len(overtakers)>skip_limit or (protected and any(k in overtakers[1:] for k in lost)):
            raise ValueError("ready job lost a protected turn")
        joined.append(dict(trial=b["trial"],budget=budget,policy=b["policy"],index=ids[uid],**row,
                           overtaken_by=" ".join(map(str,overtakers)),
                           displaced_by=" ".join(map(str,lost)),ttft_ms=s.get("ttft_ms")))
    return joined


def read(folder,binary,*,turns=False,repeats=False):
    ref = None if turns or repeats else questions()
    seed = REPEAT_SEED if repeats else TURN_SEED if turns else HOLDOUT
    trials = []
    for trial,variant in (REPEAT_ORDER if repeats else TURN_ORDER if turns else ORDER):
        expected = REPEATS[trial-1] if repeats else TURN_WORKLOAD if turns else WORKLOAD
        tag = f"{trial}-{variant}"
        policy,budget = (variant,640) if turns or repeats else ("adaptive",variant)
        trials.append((trial,tag,policy,budget,expected))
    return read_trials(folder,binary,trials,seed,reverse=not repeats,ref=ref)


def read_trials(folder,binary,trials,seed,*,reverse=False,ref=None,capacity=False):
    jobs, records = [], []
    common = None
    for trial,tag,policy,budget,expected in trials:
        b = json.loads((folder/(tag+".jsonl")).read_text(encoding="utf8"))
        cfg = b["config"]
        stamp = (cfg["tokenflow"],cfg["qwen.gguf"],(b["gpu"] or {}).get("name"),
                 (b["gpu"] or {}).get("driver_version"))
        if common is None:
            common = stamp
        if (stamp!=common or cfg["workload"]!=expected or cfg["scenario_seed"]!=seed or
                cfg["warm_width"]!=2 or b["trial"]!=trial or b["mode"]!="shadow" or
                b["max_queue_ms"]!=TARGET or b["counts"]["rejected"]!=b["counts"]["queue_expired"]):
            raise ValueError("configuration or queue outcome changed")
        path = folder/(tag+".trace")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=cfg["trace_sha256"]:
            raise ValueError("trace checksum mismatch")
        log = raw.decode("ascii")
        audit = replay(path,binary)
        inputs = [(s["id"],s["lang"],s["limit"],audit[s["trace_id"]]["prompt"]) for s in b["samples"]]
        if ref is None or (not reverse and records[-1]["trial"]!=trial):
            if digest([r[:3] for r in inputs])!=expected:
                raise ValueError("unexpected holdout")
            ref = inputs
        if inputs!=(ref if trial==1 or not reverse else ref[::-1]):
            raise ValueError("changed prompts, order or token counts")
        validate_arrivals([b],inputs,[(RATE,policy)],budget=budget)
        batch=match(b,log,audit)
        if capacity:
            _,extra,totals = audit_kv(log,audit,budget)
            b["capacity"]=dict(totals,total_rounds=log.count("\nT "))
            for row in batch:
                row["above_sum"]=extra.get(row["trace_id"],0)
        jobs.extend(batch)
        records.append(b)
    return jobs,records


def score(rows,key):
    observed = [r for r in rows if r[key] is not None]
    def wrong(r,name):
        return (r[name]>=TARGET)!=bool(r["expired"])
    fp = sum(wrong(r,key) and not r["expired"] for r in observed)
    fn = sum(wrong(r,key) and r["expired"] for r in observed)
    return dict(stage=key,observed=len(observed),unknown=len(rows)-len(observed),fp=fp,fn=fn,
                errors=fp+fn,point_errors_same_rows=sum(wrong(r,"point_ms") for r in observed),
                corrected=sum(wrong(r,"point_ms") and not wrong(r,key) for r in observed),
                regressed=sum(not wrong(r,"point_ms") and wrong(r,key) for r in observed))


def tables(jobs, records, *, turns=False,repeats=False):
    effects,outcomes = [],[]
    for trial in (*sorted({b["trial"] for b in records}),"all"):
        for variant in PAIR if repeats else POLICIES if turns else BUDGETS:
            policy,budget = (variant,640) if turns or repeats else ("adaptive",variant)
            group = [r for r in jobs if r["budget"]==budget and r["policy"]==policy
                     and trial in (r["trial"],"all")]
            batches = [b for b in records if b["config"]["budget"]==budget and b["policy"]==policy
                       and trial in (b["trial"],"all")]
            effects.extend(dict(trial=trial,budget=budget,policy=policy,**score(group,k)) for k in STAGES)
            valid = [r for r in group if r["no_future_ms"] is not None]
            outcomes.append(dict(trial=trial,budget=budget,policy=policy,**summarize(batches),
                         backfills=sum(b["counts"]["bypasses"] for b in batches),
                         overtaken=sum(r["skips"]>0 for r in group),
                         displaced=sum(bool(r["displaced_by"]) for r in group),
                         displaced_expired=sum(r["expired"] for r in group if r["displaced_by"]),
                         displaced_twice=sum(len(r["displaced_by"].split())>=2 for r in group),
                         displaced_after_skip=sum(bool(set(r["displaced_by"].split()) &
                             set(r["overtaken_by"].split()[1:])) for r in group),
                         isolated=len(valid),
                         later_dispatch=sum(r["actual_ms"]-r["no_future_ms"]>.001 for r in valid),
                         earlier_dispatch=sum(r["actual_ms"]-r["no_future_ms"]<-.001 for r in valid),
                         newly_expired=sum(r["no_future_ms"]<TARGET and r["expired"] for r in valid)))
    return effects,outcomes


def contrasts(jobs):
    """Pair by trial and issue index. Input identity is checked by read()."""
    def timely(r):
        return not r["expired"] and r["ttft_ms"]<=TARGET
    policies = {p:{(r["trial"],r["index"]):r for r in jobs if r["policy"]==p} for p in PAIR}
    before,after = (policies[p] for p in PAIR)
    if not before or before.keys()!=after.keys():
        raise ValueError("missing paired client outcome")
    result = []
    for trial in (*sorted({r["trial"] for r in jobs}),"all"):
        for cap in (32,96,256,"all"):
            pairs = [(timely(r),timely(after[key])) for key,r in before.items()
                     if trial in ("all",r["trial"]) and cap in ("all",r["limit"])]
            gained,lost = pairs.count((False,True)),pairs.count((True,False))
            result.append(dict(trial=trial,cap=cap,n=len(pairs),both=pairs.count((True,True)),
                               gained=gained,lost=lost,neither=pairs.count((False,False)),delta=gained-lost))
    return result


def dashboard(jobs, outcomes, turns, repeats):
    # Only validated numerical rows, no message IDs, prompt or completion text.
    fields = ("trial","budget","policy","index","prompt","limit","active","waiting","used",
              "arrival_ms",*STAGES,"actual_ms","expired","overtaken_by","displaced_by","ttft_ms")
    rows = [rounded({k:r[k] for k in fields}) for r in jobs]
    stats = [rounded(r) for r in outcomes if r["trial"]=="all"]
    payload = json.dumps(dict(turns=turns or repeats,repeats=repeats,rows=rows,stats=stats),
                         allow_nan=False,separators=(",",":"))
    template = Path(__file__).with_name("dispatch.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/",payload.replace("<","\\u003c"))


def render(jobs,records,out,*,turns=False,repeats=False):
    out.mkdir(parents=True,exist_ok=True)
    effects,outcomes = tables(jobs,records,turns=turns,repeats=repeats)
    for name,table in (("requests",jobs),("changes",effects),("outcomes",outcomes)):
        write_csv(out/(name+".csv"),table)
    env = conditions(records)
    for r,b in zip(env,records,strict=True):
        r.update(policy=b["policy"],budget=b["config"]["budget"])
    write_csv(out/"conditions.csv",env)
    if turns or repeats:
        write_csv(out/"contrasts.csv",contrasts(jobs))
    (out/"index.html").write_text(dashboard(jobs,outcomes,turns,repeats),encoding="utf8",newline="\n")
    return effects


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--replay",type=Path,default=Path("build-cpu/dispatch_replay"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--turns",action="store_true",help="read new-workload policy comparison")
    mode.add_argument("--repeats",action="store_true",help="read four independent workloads")
    args = cli.parse_args()
    jobs,records = read(args.source,args.replay,turns=args.turns,repeats=args.repeats)
    for line in render(jobs,records,args.output,turns=args.turns,repeats=args.repeats):
        if line["trial"]=="all":
            print("{budget} {policy} {stage}: {errors}/{observed} different, {unknown} unknown".format(**line))
