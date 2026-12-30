"""Validate an additive first-text timeline and inclusive per-request model observations."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from dashboard import quantile
from dialogue import DIGEST
from history_load import RATES,WIDTH,histories,name
from history_report import audit
from mixed_report import MODEL_SHA,write_csv
from slot_report import require
from timing_load import CONFIG,PLAN

PHASES=("inbox_ms","tokenize_ms","queue_ms","first_text_service_ms")


def phases(sample):
    require(sample.get("ok") and sample["status"]==200,"incomplete timed request")
    t=sample.get("timing_v1",{})
    counts=("prefill_tokens","decode_tokens","prefill_rounds","decode_rounds","first_text_rounds")
    required=(*PHASES,*counts,"first_text_server_ms","model_batch_ms","first_text_model_batch_ms")
    require(isinstance(t,dict) and all(type(t.get(k)) in (int,float) and
            math.isfinite(t[k]) and t[k]>=0 for k in required),"missing or invalid timing value")
    require(all(type(t[k]) is int for k in counts),"noninteger token or round count")
    reused=sample.get("reused_prompt_tokens",0)
    require(t["prefill_tokens"]==sample["prompt"]-reused and
            t["decode_tokens"]==sample["tokens"]-(sample["finish"]=="length"),
            "per-request token accounting")
    rounds=t["prefill_rounds"]+t["decode_rounds"]
    require(t["prefill_tokens"]>=t["prefill_rounds"]>0 and
            t["decode_tokens"]==t["decode_rounds"] and
            t["prefill_rounds"]<=t["first_text_rounds"]<=rounds,"invalid request progress")
    require(abs(t["inbox_ms"]+t["tokenize_ms"]+t["queue_ms"]-sample["wait_ms"])<1e-4,
            "waiting phases do not sum to admission time")
    require(abs(sum(t[k] for k in PHASES)-t["first_text_server_ms"])<1e-4,
            "first-text phases do not sum")
    require(t["first_text_model_batch_ms"]<=min(t["first_text_service_ms"],t["model_batch_ms"])+1e-4
            and t["model_batch_ms"]<=sample["service_ms"]+1e-4
            and t["first_text_server_ms"]<=sample["ttft_ms"]+.2
            and t["first_text_service_ms"]<=sample["service_ms"]+1e-4,"inconsistent timing bounds")
    # The server clock already includes waiting for a complete UTF-8 fragment.
    # The client also observes HTTP parsing, SSE encoding, transport and reading.
    return dict(**{k:t[k] for k in PHASES},first_text_server_ms=t["first_text_server_ms"],
                first_text_model_batch_ms=t["first_text_model_batch_ms"],model_batch_ms=t["model_batch_ms"],
                prefill_tokens=t["prefill_tokens"],decode_tokens=t["decode_tokens"],
                prefill_rounds=t["prefill_rounds"],decode_rounds=t["decode_rounds"],
                first_text_rounds=t["first_text_rounds"],
                client_extra_ms=sample["ttft_ms"]-t["first_text_server_ms"])


def timed_batch(b,source,identity,slots,*,prefix_limit=None,serial=False):
    """Both replays use 64-token chunks and the same sessions in every trial."""
    batch=audit(b,source,prefix_limit=prefix_limit,serial=serial)
    for r,s in zip(batch,b["samples"],strict=True):
        require(r["completed"]==1,"request failure in diagnostics")
        sig=(s["id"],s["lang"],s["prompt"])
        key=(r["session"],r["turns"])
        require(identity.setdefault(key,sig)==sig,"unpaired diagnostic requests")
        r.update(phases(s))
        require(r["prefill_rounds"]==(r["prefill_tokens"]+63)//64,"wrong prefill chunk count")
        require(r["wait_ms"]+s["service_ms"]<=r["e2e_ms"]+.2,"server exceeds client duration")
    require(len({identity[(i,3)][0] for i in range(WIDTH//2)})==WIDTH//2,"duplicate history")
    for k in ("prefill_tokens","decode_tokens"):
        require(sum(r[k] for r in batch)==b["counters"][k],"timing totals disagree")
    # Each active sequence contributes one observation to a synchronized call.
    # Counting participants is additive, summing their model durations is not.
    rounds=[r["prefill_rounds"]+r["decode_rounds"] for r in batch]
    steps=b["counters"]["steps"]
    require(type(steps) is int and max(rounds)<=steps<=sum(rounds)<=steps*slots,
            "impossible model batch width")
    return batch


def slowest(rows):
    # Select by the full client latency before averaging any of its parts.
    return sorted(rows,key=lambda r:(-r["ttft_ms"],r["trial"],r["index"]))[:math.ceil(len(rows)/20)]


def read(folder,*,verify_data=False):
    source=histories() if verify_data else None
    identity={}
    stamp=None
    rows,conditions=[],[]
    for trial,arm,rate in PLAN:
        b=json.loads((folder/name(trial,arm,rate)).read_text(encoding="utf8"))
        config,gpu=b["config"],b["gpu"]
        actual=(config,gpu["name"],gpu["driver_version"])
        if stamp is None:
            stamp=actual
        require(stamp==actual and (b["trial"],b["arm"],b["rate"])==(trial,arm,rate)
                and all(config[k]==v for k,v in CONFIG.items()) and config["qwen.gguf"]==MODEL_SHA
                and config["data_sha256"]==DIGEST and config["backend"]=="b13689"
                and len(config["tokenflow"])==64 and config["slots"]==4 and config["budget"]==8192,
                "diagnostic settings changed")
        raw=timed_batch(b,source,identity,4)
        rows.extend(raw)
        conditions.append(dict(trial=trial,arm=arm,rate=rate,**gpu,steps=b["counters"]["steps"],
            max_lag_ms=max(r["lag_ms"] for r in raw)))
    return rows,conditions


def summarize(rows):
    for trial in (1,2,"all"):
        for rate in RATES:
            for arm in ("off","pool8"):
                batch=[r for r in rows if trial in ("all",r["trial"]) and r["rate"]==rate and r["arm"]==arm]
                tail=slowest(batch)
                p95=quantile([r["ttft_ms"] for r in batch],95)
                for group,values in (("all",batch),("slowest_5pct",tail)):
                    phases={k:mean(r[k] for r in values) for k in PHASES}
                    yield dict(trial=trial,rate=rate,arm=arm,selection=group,n=len(values),ttft_p95_ms=p95,
                        ttft_mean_ms=mean(r["ttft_ms"] for r in values),**phases,
                        first_text_server_mean_ms=sum(phases.values()),
                        client_extra_mean_ms=mean(r["client_extra_ms"] for r in values),
                        first_model_mean_ms=mean(r["first_text_model_batch_ms"] for r in values),
                        reused_mean=mean(r["reused"] for r in values))


def render(data,out):
    rows,conditions=data
    summary=list(summarize(rows))
    out.mkdir(parents=True,exist_ok=True)
    for key,values in (("requests",rows),("conditions",conditions),("summary",summary)):
        write_csv(out/(key+".csv"),values)
    fields=("trial","arm","rate","index","session","turns","prompt","reused","ttft_ms",
            "wait_ms","model_batch_ms","first_text_model_batch_ms","first_text_server_ms",
            "first_text_rounds","prefill_rounds","prefill_tokens","client_extra_ms",*PHASES)
    payload=json.dumps([{k:r[k] for k in fields} for r in rows],allow_nan=False,separators=(",",":"))
    template=Path(__file__).with_name("timing.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf8",newline="\n")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true")
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data),args.output):
        if r["trial"]=="all" and r["selection"]=="slowest_5pct":
            print("{rate:g} {arm}: slowest {n}, inbox {inbox_ms:.1f}, tokenize {tokenize_ms:.1f}, "
                  "queue {queue_ms:.1f}, first-text service {first_text_service_ms:.1f} ms".format(**r))
