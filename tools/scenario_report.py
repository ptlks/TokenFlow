"""Verify paired trial data and separate shadow errors from real client outcomes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from admission_report import REASONS, load as old_runs, summarize
from arrival_report import validate as validate_arrivals
from mixed_report import quantile, write_csv
from scenarios import DRAWS, HOLDOUT, LIMITS, MODES, ORDER, QUORUM, RATE, SIZE, TARGET, digest

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = "7c5d1f34d78001cf29788f779fb4049aa8fb8382642cdd75b2a7c58d60da22a4"


def validate_sample(s, mode):
    if "error" in s:
        raise ValueError("transport error")
    pred, reason = s.get("predicted_wait_ms"), s.get("reason")
    fields = {"expired_draws","draws","scenario_us"}
    if s["status"]==429:
        if reason not in REASONS or any(k in s for k in ("ttft_ms","finish","tokens")):
            raise ValueError("invalid rejection")
        if reason=="queue_full":
            if pred is not None or fields.intersection(s):
                raise ValueError("queue overflow cannot carry forecasts")
            return
        if s["max_queue_ms"]!=TARGET:
            raise ValueError("wrong deadline")
    elif reason or (s["tokens"]>=2) != ("tpot_ms" in s):
        raise ValueError("invalid completion")
    elif "tpot_ms" in s and not 0<=s["tpot_ms"]<=s["e2e_ms"]:
        raise ValueError("invalid per-token timing")
    if not 0<=s["wait_ms"]<=s["e2e_ms"]:
        raise ValueError("invalid wait clock")
    if reason!="queue_predicted" and (reason=="queue_expired")!=(s["wait_ms"]>=TARGET):
        raise ValueError("inconsistent queue timeout")
    # An already-expired job may be dropped before forecasting starts.
    if pred is None and reason=="queue_expired" and not fields.intersection(s):
        return
    if pred is None or not math.isfinite(pred) or pred<0:
        raise ValueError("missing or invalid forecast")
    sampled = mode=="risk-shadow" or (mode=="consensus" and pred>=TARGET)
    if fields.intersection(s)!=(fields if sampled else set()):
        raise ValueError("unexpected scenario fields")
    if sampled and (s["draws"]!=DRAWS or type(s["expired_draws"]) is not int
                    or not 0<=s["expired_draws"]<=DRAWS or not math.isfinite(s["scenario_us"])
                    or s["scenario_us"]<0):
        raise ValueError("invalid scenario measurement")
    denied = pred>=TARGET and (mode=="predict" or
                              (mode=="consensus" and s["expired_draws"]>=QUORUM))
    if denied != (reason=="queue_predicted"):
        raise ValueError("early rejection inconsistent with decision rule")


def validate(records):
    if [(b["trial"],b["mode"]) for b in records]!=ORDER:
        raise ValueError("incomplete or reordered runs")
    cfg = records[0]["config"]
    if (cfg["scenario_seed"],cfg["draws"],cfg["quorum"],cfg["workload"])!=(
            HOLDOUT,DRAWS,QUORUM,WORKLOAD):
        raise ValueError("unexpected experiment configuration")
    sizes = {}
    for b in records:
        if b["config"]!=cfg or b["max_queue_ms"]!=TARGET or len(b["samples"])!=SIZE:
            raise ValueError("changed settings or workload size")
        keys = [(r["id"],r["lang"],r["limit"]) for r in b["samples"]]
        if digest(keys if b["trial"]==1 else keys[::-1])!=WORKLOAD:
            raise ValueError("unexpected test questions or caps")
        ref = []
        for r in b["samples"]:
            if r["status"]==200:
                if not 0<r["prompt"]<=4096-r["limit"]:
                    raise ValueError("invalid prompt size")
                sizes.setdefault(r["id"],r["prompt"])
            ref.append((r["id"],r["lang"],r["limit"],sizes.get(r["id"])))
        validate_arrivals([b],ref,[(RATE,"adaptive")])
        for r in b["samples"]:
            validate_sample(r,b["mode"])
        denied = Counter(s.get("reason") for s in b["samples"])
        if any(b["counts"][reason]!=denied[reason] for reason in REASONS):
            raise ValueError("HTTP and server rejection counts differ")
    if len({(b["gpu"]["name"],b["gpu"]["driver_version"]) if b["gpu"] else None
            for b in records})!=1:
        raise ValueError("device changed")


def load(path):
    files = [path/f"{t}-{m}.jsonl" for t,m in ORDER] if path.is_dir() else [path]
    records = [json.loads(line) for f in files for line in f.read_text(encoding="utf8").splitlines()]
    validate(records)
    return records


def audit(rows, quorum):
    # Never impute the fate of a request rejected early on a different queue.
    if any(s.get("reason")=="queue_predicted" for s in rows):
        raise ValueError("cannot label an early rejection")
    counts = Counter()
    timely_fp = 0
    for r in rows:
        if r.get("predicted_wait_ms") is None:
            continue
        predicted = r["predicted_wait_ms"]>=TARGET and (not quorum or r["expired_draws"]>=quorum)
        actual = r.get("reason")=="queue_expired"
        counts[predicted,actual] += 1
        if predicted and not actual and r["ttft_ms"]<=TARGET:
            timely_fp += 1
    n = sum(counts.values())
    tp,fp,fn,tn = counts[True,True],counts[True,False],counts[False,True],counts[False,False]
    return dict(quorum=quorum,n=n,missing=len(rows)-n,tp=tp,fp=fp,fn=fn,tn=tn,
                timely_fp=timely_fp,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,errors=fp+fn)


def strata(records):
    rows = []
    for rate in sorted({b["rate"] for b in records}):
        for trial in (1,2,"all"):
            batches = [b for b in records if b["rate"]==rate and trial in ("all",b["trial"])]
            for cap in (*LIMITS,"all"):
                groups = [[s for s in b["samples"] if cap in ("all",s["limit"])] for b in batches]
                group = [s for part in groups for s in part]
                for threshold in ((0,QUORUM) if records[0]["mode"]=="risk-shadow" else (0,)):
                    rows.append(dict(rate=rate,trial=trial,cap=cap,**audit(group,threshold),
                                     random_expected_tp=sum(matched_control(part,threshold)
                                                            for part in groups)))
    return rows


def matched_control(rows, quorum):
    # Within a trial, keep as many point-positive flags as the new rule.
    # Uniform sampling without replacement gives k * positives / population.
    flagged = [s for s in rows if s.get("predicted_wait_ms",0)>=TARGET]
    if not flagged:
        return 0.0
    k = sum(not quorum or s["expired_draws"]>=quorum for s in flagged)
    return k*sum(s.get("reason")=="queue_expired" for s in flagged)/len(flagged)


def outcomes(records):
    result = []
    for trial in (1,2,"all"):
        for mode in MODES:
            batches = [b for b in records if b["mode"]==mode and trial in (b["trial"],"all")]
            samples = [s for b in batches for s in b["samples"]]
            costs = [s["scenario_us"] for s in samples if "scenario_us" in s]
            row = dict(trial=trial,mode=mode,rate=RATE,**summarize(batches),
                       sampled=len(costs),scenario_p95_us=quantile(costs,.95) if costs else None)
            for cap in LIMITS:
                waits = [s["wait_ms"] for s in samples if s["status"]==200 and s["limit"]==cap]
                row[f"wait_p95_{cap}_ms"] = quantile(waits,.95) if waits else None
            result.append(row)
    return result


def conditions(records):
    # The device snapshot is system-wide and taken before the timed arrivals.
    # A shift flags a run for inspection. It never drops or reweights requests.
    def reading(b, key):
        try:
            return int((b["gpu"] or {}).get(key))
        except (ValueError,TypeError):
            return None
    vram = [reading(b,"memory.used") for b in records]
    known = [x for x in vram if x is not None]
    reference = known[0] if known else None
    rows = []
    for b,mem in zip(records,vram,strict=True):
        tpot = [s["tpot_ms"] for s in b["samples"] if "tpot_ms" in s]
        delta = mem-reference if mem is not None else None
        rows.append(dict(trial=b["trial"],mode=b["mode"],memory_mib=mem,
                         delta_mib=delta,inspect=abs(delta)>512 if delta is not None else None,
                         temperature_c=reading(b,"temperature.gpu"),
                         tpot_p50_ms=quantile(tpot,.5) if tpot else None,
                         tpot_p95_ms=quantile(tpot,.95) if tpot else None,
                         max_lag_ms=max(s["lag_ms"] for s in b["samples"])))
    return rows


def repeat_table(records, path):
    # Check identical executable, order, caps and device using the same contract.
    # Return a separate table. Never feed the repeat into the main trial totals.
    repeat = json.loads(path.read_text(encoding="utf8"))
    validate([*records[:-1],repeat])
    both = [records[-1],repeat]
    # Keep the initial warm-device reading as the reference across both tables.
    environments = conditions([*records,repeat])[-2:]
    result = []
    for label,b,env in zip(("original","repeat"),both,environments,strict=True):
        r = summarize([b])
        for threshold in (0,QUORUM):
            result.append(dict(run=label,**env,completed=r["completed"],on_time=r["on_time"],
                               **audit(b["samples"],threshold),
                               random_expected_tp=matched_control(b["samples"],threshold)))
    return result


def dashboard(records, repeat):
    # Allow-list numerical fields. No prompt IDs, text or server errors in HTML.
    samples = [[b["trial"],s["index"]+1,s["limit"],s["predicted_wait_ms"],s["expired_draws"],
                s["wait_ms"],s["status"]==429,s.get("ttft_ms")]
               for b in records if b["mode"]=="risk-shadow" for s in b["samples"]
               if "expired_draws" in s]
    metrics = ["trial","mode","sent","on_time","late","completed","queue_predicted",
               "queue_expired","queue_full","rejection_mean_ms","wait_p95_256_ms"]
    live = [{k:r[k] for k in metrics} for r in outcomes(records)]
    payload = json.dumps(dict(samples=samples,live=live,runs=conditions(records),repeat=repeat),
                         allow_nan=False,separators=(",",":"))
    template = Path(__file__).with_name("scenarios.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/",payload.replace("<","\\u003c"))


def render(records, out, *, repeat_path=None):
    repeat = repeat_table(records,repeat_path) if repeat_path else []
    out.mkdir(parents=True,exist_ok=True)
    previous = old_runs(ROOT/"results/admission/shadow.jsonl",shadow=True)
    observed = [b for b in records if b["mode"]=="risk-shadow"]
    write_csv(out/"previous.csv",strata(previous))
    write_csv(out/"paired.csv",strata(observed))
    write_csv(out/"outcomes.csv",outcomes(records))
    write_csv(out/"conditions.csv",conditions(records))
    if repeat:
        write_csv(out/"repeat.csv",repeat)
    (out/"index.html").write_text(dashboard(records,repeat),encoding="utf8",newline="\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--repeat-shadow",type=Path,help="separate second-trial risk-shadow JSONL")
    args = parser.parse_args()
    data = load(args.source)
    render(data,args.output,repeat_path=args.repeat_shadow)
    if args.source.is_dir():
        with (args.output/"scenarios.jsonl").open("x",encoding="utf8",newline="\n") as out:
            for batch in data:
                print(json.dumps(batch,allow_nan=False,separators=(",",":")),file=out)
    for r in outcomes(data)[-len(MODES):]:
        print("{mode}: {on_time} on time, {late} late, {rejected} rejected".format(**r))
