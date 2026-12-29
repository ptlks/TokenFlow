"""Validate all attempts, including HTTP 429s, and compare first-token targets."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from admission import AUDIT_TRIALS, ORDER, MODES, RATES, TARGET, TRIALS
from arrival_report import reference, stats, validate as validate_arrivals
from mixed import LIMITS
from mixed_report import quantile, write_csv

REASONS = ("queue_full", "queue_expired", "queue_predicted")


def validate(records, *, shadow=False):
    order = ([(trial,"shadow",rate) for trial,(_,rates) in enumerate(AUDIT_TRIALS,1)
              for rate in rates] if shadow else ORDER)
    keys = [(r["trial"],r["mode"],r["rate"]) for r in records]
    if keys != order:
        raise ValueError("missing, duplicate or reordered admission trial")
    validate_arrivals(records,reference(),[(rate,"adaptive") for _,_,rate in order])
    for b in records:
        mode = b["mode"]
        limit = 0 if mode == "off" else TARGET
        if b["max_queue_ms"] != limit:
            raise ValueError("queue threshold changed")
        denied = Counter()
        for s in b["samples"]:
            prediction = s.get("predicted_wait_ms")
            reason = s.get("reason")
            if "error" in s:
                raise ValueError("transport or parsing error")
            if prediction is not None:
                if mode not in ("predict","shadow") or not math.isfinite(prediction) or prediction<0:
                    raise ValueError("invalid queue forecast")
                if (reason=="queue_predicted") != (mode=="predict" and prediction>=limit):
                    raise ValueError("forecast disagrees with admission decision")
            if s["status"]==200:
                if reason or (limit and s["wait_ms"]>=limit):
                    raise ValueError("late admission or spurious rejection")
                tpot = s.get("tpot_ms")
                if ((s["tokens"]>=2) != (tpot is not None)
                        or (tpot is not None and not (math.isfinite(tpot) and tpot>=0))):
                    raise ValueError("invalid per-token timing")
                if mode in ("predict","shadow") and prediction is None:
                    raise ValueError("missing forecast for admitted request")
                continue
            if reason not in REASONS or any(k in s for k in ("ttft_ms","tokens","finish")):
                raise ValueError("unclassified or streamed rejection")
            denied[reason] += 1
            if reason=="queue_full":
                if prediction is not None:
                    raise ValueError("queue overflow before admission must not have a forecast")
                continue
            if not limit or s["max_queue_ms"]!=limit or not 0<=s["wait_ms"]<=s["e2e_ms"]:
                raise ValueError("invalid queue rejection clock")
            if reason=="queue_predicted" and prediction is None:
                raise ValueError("missing forecast rejection detail")
            if reason=="queue_expired" and s["wait_ms"]<limit:
                raise ValueError("expiration fired too early")
        if any(b["counts"][key]!=denied[key] for key in REASONS):
            raise ValueError("rejection counts disagree with HTTP results")


def load(source, *, shadow=False):
    trials = AUDIT_TRIALS if shadow else TRIALS
    files = ([source/f"{trial}-{mode}.jsonl" for trial,(modes,_) in enumerate(trials,1)
              for mode in modes] if source.is_dir() else [source])
    records = [json.loads(line) for f in files for line in f.read_text(encoding="utf8").splitlines()]
    validate(records,shadow=shadow)
    return records


def coverage_ms(sorted_ttft, sent, percent):
    """Earliest observed target covering at least this share of ALL attempts."""
    if not 0<len(sorted_ttft)<=sent or not 0<percent<=100:
        raise ValueError("invalid coverage request")
    rank = (sent*percent+99)//100
    return sorted_ttft[rank-1] if rank<=len(sorted_ttft) else None


def summarize(group):
    rows = [r for b in group for r in b["samples"]]
    ok = [s for s in rows if s["status"]==200]
    fast = [s for s in ok if s["ttft_ms"]<=TARGET]
    refused = [s for s in rows if s["status"]==429]
    durations = [stats(b) for b in group]
    elapsed = sum(r["elapsed_s"] for r in durations)
    counts = Counter(s["reason"] for s in refused)
    delays = [s["e2e_ms"] for s in refused]
    ttft = sorted(s["ttft_ms"] for s in ok)
    e2e = [s["e2e_ms"] for s in ok]
    tpot = [s["tpot_ms"] for s in ok if s["tokens"]>=2]
    out = dict(sent=len(rows), completed=len(ok), on_time=len(fast), late=len(ok)-len(fast),
               rejected=len(refused), on_time_pct=100*len(fast)/len(rows),
               on_time_per_s=len(fast)/elapsed, completed_per_s=len(ok)/elapsed,
               **{reason:counts[reason] for reason in REASONS},
               rejection_mean_ms=mean(delays) if delays else None,
               rejection_p95_ms=quantile(delays,.95) if delays else None,
               rejection_total_s=sum(delays)/1000,
               peak_queue=max(d["queue_peak"] for d in durations),
               max_lag_ms=max(d["max_lag_ms"] for d in durations),
               max_wait_ms=max(s["wait_ms"] for s in ok),
               ttft_p95_ms=quantile(ttft,.95), ttft_p99_ms=quantile(ttft,.99),
               e2e_p95_ms=quantile(e2e,.95), e2e_p99_ms=quantile(e2e,.99),
               mean_e2e_ms=mean(e2e), tpot_count=len(tpot),
               tpot_p95_ms=quantile(tpot,.95) if tpot else None,
               tpot_p99_ms=quantile(tpot,.99) if tpot else None,
               visible_tokens=sum(s["tokens"] for s in ok))
    for percent in (50,95,99):
        out[f"coverage_{percent}_ms"] = coverage_ms(ttft,len(rows),percent)
    for cap in LIMITS:
        out[f"completed_{cap}"] = sum(s["limit"]==cap for s in ok)
        out[f"on_time_{cap}"] = sum(s["limit"]==cap for s in fast)
    return out


def table(records):
    return [dict(trial=t,mode=m,rate=r,**summarize(
                [b for b in records if b["mode"]==m and b["rate"]==r and t in (b["trial"],"all")]))
            for t in (1,2,"all") for r in RATES for m in MODES]


def audit(rows, cutoff):
    # Only a request for which we saw a prediction can be classified.
    observed = [s for s in rows if "predicted_wait_ms" in s]
    matrix = Counter((s["predicted_wait_ms"]>=cutoff, s.get("reason")=="queue_expired")
                     for s in observed)
    tp,fp,fn,tn = matrix[True,True],matrix[True,False],matrix[False,True],matrix[False,False]
    return dict(cutoff_ms=cutoff, n=len(observed), missing=len(rows)-len(observed),
                predicted_expired=tp+fp, actual_expired=tp+fn, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                false_positive_rate=fp/(fp+tn) if fp+tn else None)


def audit_table(records):
    return [dict(trial=t,rate=r,**audit([s for b in records if b["rate"]==r
                 and t in ("all",b["trial"]) for s in b["samples"]],cutoff))
            for t in (1,2,"all") for r in RATES for cutoff in (1500,1750,TARGET,2250,2500)]


def dashboard(records, shadow=None):
    # Never interpolate prompt IDs, model output or arbitrary server error text.
    series = []
    for b in records + (shadow or []):
        samples = [[s["limit"],s.get("reason","ok"),s.get("ttft_ms"),s["e2e_ms"],
                    s.get("predicted_wait_ms"),s.get("wait_ms")] for s in b["samples"]]
        series.append(dict(mode=b["mode"],trial=b["trial"],rate=b["rate"],samples=samples))
    payload = json.dumps(series, allow_nan=False, separators=(",",":")).replace("<","\\u003c")
    template = Path(__file__).with_name("admission.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/",payload)


def render(records,out,shadow=None):
    out.mkdir(exist_ok=True,parents=True)
    result = table(records)
    write_csv(out/"summary.csv",result)
    (out/"index.html").write_text(dashboard(records,shadow), encoding="utf8", newline="\n")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="directory from admission.py or combined JSONL")
    parser.add_argument("output",type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--shadow",action="store_true",help="evaluate forecasts against observed expirations")
    options.add_argument("--audit-source",type=Path,help="include a separate shadow run in the interactive page")
    args = parser.parse_args()
    records = load(args.source,shadow=args.shadow)
    if args.shadow:
        args.output.mkdir(exist_ok=True,parents=True)
        rows = audit_table(records)
        write_csv(args.output/"shadow.csv",rows)
        for row in rows:
            if row["trial"]=="all" and row["cutoff_ms"]==TARGET:
                print("{rate:g}/s {n} evaluated, TP={tp} FP={fp} FN={fn} TN={tn}".format(**row))
    else:
        shadow = load(args.audit_source,shadow=True) if args.audit_source else None
        for row in render(records,args.output,shadow):
            if row["trial"]=="all":
                print("{rate:g}/s {mode}: {on_time} on time, {late} late, {rejected} rejected".format(**row))
    if args.source.is_dir():
        name = "shadow.jsonl" if args.shadow else "admission.jsonl"
        with (args.output/name).open("w",encoding="utf8",newline="\n") as out:
            for record in records:
                print(json.dumps(record,allow_nan=False,separators=(",",":")),file=out)
