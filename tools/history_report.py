"""Audit scheduled arrival times and pair every result, including failures, by history."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from dashboard import quantile
from dialogue import DIGEST
from history_load import (ARMS,CONFIG,LIMIT,PLAN,RATES,TARGET_TPOT,TARGET_TTFT,WIDTH,
                          histories,name,schedule)
from mixed_report import MODEL_SHA,write_csv
from slot_report import require


def audit(b,source=None,*,prefix_limit=None,serial=False):
    trial,arm,rate=b["trial"],b["arm"],b["rate"]
    rows=b["samples"]
    counts=b["counters"]
    limit=ARMS[arm][0] if prefix_limit is None else prefix_limit
    ref=list(schedule(trial,rate))
    require(len(rows)==len(ref)==WIDTH,"missing arrivals")
    starts={}
    result=[]
    for i,(s,(client,turns,n,at)) in enumerate(zip(rows,ref,strict=True)):
        deferred=max(0.,starts[client][1]-at*1000) if serial and turns==5 else 0.
        require((s["index"],s["session"],s["turns"],s["group"])==(i,client,turns,n) and
                abs(s["at_ms"]-at*1000)<1e-6 and deferred-1e-6<=s["lag_ms"]<deferred+1000 and
                s["lag_ms"]>=0 and
                math.isfinite(s["e2e_ms"]) and s["e2e_ms"]>0,"wrong schedule or clock")
        sent=s["at_ms"]+s["lag_ms"]
        ok=s.get("ok",False)
        hit=s.get("reused_prompt_tokens",0)
        if source is not None:
            item,first,second=source[client]
            require(s["id"]==item[0] and s["lang"]==item[1],"wrong history")
            if ok:
                require(s["prompt"]==(first if turns==3 else second),"tokenizer changed")
        if ok:
            require(s["status"]==200 and 0<s["tokens"]<=LIMIT and
                    s["finish"]==("length" if s["tokens"]==LIMIT else "stop")
                    and 0<=s["wait_ms"]<=s["e2e_ms"] and 0<s["ttft_ms"]<=s["e2e_ms"]
                    and len(s["output_sha256"])==64,"invalid completion")
            if s["tokens"]>1:
                require(0<s["tpot_ms"]<=s["service_ms"]<=s["e2e_ms"],"invalid TPOT")
            require((arm=="off")==("reused_prompt_tokens" not in s)
                    and 0<=hit<s["prompt"] and hit%64==0,"unexpected reuse")
        else:
            require(s["status"]==429 and not hit and s.get("reason")=="queue_full",
                    "unexpected request failure")
        if turns==3:
            require(client not in starts and not hit,"cross-session reuse")
            starts[client]=(s,sent+s["e2e_ms"])
        prior,end=starts[client]
        require((prior["id"],prior["lang"])==(s["id"],s["lang"]),"history identity changed")
        if hit:
            require(prior.get("ok") and hit<=prior["prompt"] and arm!="off","impossible prefix length")
        good=ok and s["tokens"]>1 and s["ttft_ms"]<=TARGET_TTFT and s["tpot_ms"]<=TARGET_TPOT
        result.append(dict(trial=trial,arm=arm,rate=rate,index=i,session=client,turns=turns,group=n,
            planned_ms=s["at_ms"],sent_ms=sent,lag_ms=s["lag_ms"],completed=int(ok),
            overlap=int(turns==5 and sent<end),reused=hit,prompt=s.get("prompt",0),output=s.get("tokens",0),
            ttft_ms=s.get("ttft_ms"),tpot_ms=s.get("tpot_ms"),wait_ms=s.get("wait_ms"),
            e2e_ms=s["e2e_ms"],met=int(good)))
    complete=[s for s in rows if s.get("ok")]
    reuse=sum(r["reused"] for r in result)
    require(counts["completed"]==len(complete) and counts["rejected"]==counts["queue_full"]==WIDTH-len(complete)
            and not any(counts[k] for k in ("cancelled","write_overflows","prefix_fallbacks"))
            and counts["tokens"]==sum(s["tokens"] for s in complete)
            and counts["decode_tokens"]==sum(s["tokens"]-(s["finish"]=="length") for s in complete)
            and counts["reused_prompt_tokens"]==reuse
            and counts["prefill_tokens"]+reuse==sum(s["prompt"] for s in complete)
            and counts["prefix_hits"]==sum(r["reused"]>0 for r in result)
            and counts["prefix_lookups"]==(len(complete) if limit else 0)
            and 0<=b["final_idle"]<=limit and 0<b["peak_reserved"]<=8192,"engine totals disagree")
    return result


def read(path,*,verify_data=False):
    source=histories() if verify_data else None
    data={}
    conditions=[]
    stamp=None
    ids={}
    for trial,arm,rate in PLAN:
        b=json.loads((path/name(trial,arm,rate)).read_text(encoding="utf8"))
        c,gpu=b["config"],b["gpu"]
        actual=(c,gpu["name"],gpu["driver_version"])
        if stamp is None:
            stamp=actual
        require(stamp==actual and (trial,arm,rate)==(b["trial"],b["arm"],b["rate"])
                and all(c[k]==v for k,v in CONFIG.items()) and c["qwen.gguf"]==MODEL_SHA
                and c["backend"]=="b13689" and c["data_sha256"]==DIGEST and len(c["tokenflow"])==64
                and c["slots"]==4 and c["budget"]==8192,"configuration changed")
        for s,r in zip(b["samples"],audit(b,source),strict=True):
            key=(r["session"],r["turns"])
            sig=(s["id"],s["lang"])
            require(ids.setdefault(key,sig)==sig,"unpaired session")
            if r["completed"]:
                require(ids.setdefault((*key,"tokens"),s["prompt"])==s["prompt"],"prompt length changed")
            data.setdefault((trial,rate,r["index"]),{})[arm]=(r,s.get("output_sha256"),s.get("finish"))
        conditions.append(dict(trial=trial,rate=rate,arm=arm,**gpu,
            evictions=b["counters"]["prefix_evictions"],steps=b["counters"]["steps"],
            peak_reserved=b["peak_reserved"],final_idle=b["final_idle"]))
    require(len({ids[(i,3)][0] for i in range(WIDTH//2)})==WIDTH//2,"duplicate history")
    controls=[]
    for trial,arm,rate in PLAN:
        if arm!="off":
            continue
        b=json.loads((path/"control"/name(trial,arm,rate)).read_text(encoding="utf8"))
        gpu=b["gpu"]
        require((b["config"],gpu["name"],gpu["driver_version"])==stamp and
                (b["trial"],b["arm"],b["rate"])==(trial,arm,rate),"cold repeat setup changed")
        baseline=audit(b,source)
        for s,r in zip(b["samples"],baseline,strict=True):
            require(ids[(r["session"],r["turns"])]==(s["id"],s["lang"]),"wrong control prompt")
            ref,digest,reason=data[(trial,rate,r["index"])]["off"]
            match=ref["completed"] and r["completed"]
            if match:
                require(ref["prompt"]==r["prompt"],"control tokenization changed")
            controls.append(dict(trial=trial,rate=rate,index=r["index"],turns=r["turns"],
                    same_as_off=int((digest,reason)==(s["output_sha256"],s["finish"])) if match else None,
                    first_ttft_ms=ref["ttft_ms"],repeat_ttft_ms=r["ttft_ms"],
                    repeat_lag_ms=r["lag_ms"],repeat_met=r["met"]))
    rows=[]
    for values in data.values():
        require(set(values)==set(ARMS),"missing arm")
        off,ref,end=values["off"]
        for mode in ARMS:
            r,digest,reason=values[mode]
            compared=off["completed"] and r["completed"]
            r["same_as_off"]=int((digest,reason)==(ref,end)) if compared else None
            r["saved_ms"]=off["ttft_ms"]-r["ttft_ms"] if compared else None
            rows.append(r)
    return rows,conditions,controls


def duration(rows):
    return (max(r["sent_ms"]+r["e2e_ms"] for r in rows)-min(r["sent_ms"] for r in rows))/1000


def summarize(rows):
    for trial in (1,2,"all"):
        for rate in RATES:
            for arm in ARMS:
                sub=[r for r in rows if r["arm"]==arm and r["rate"]==rate and trial in ("all",r["trial"])]
                elapsed=sum(duration([s for s in sub if s["trial"]==t]) for t in sorted({s["trial"] for s in sub}))
                ok=[r for r in sub if r["completed"]]
                follow=[r for r in sub if r["turns"]==5]
                def q(k,p=95):
                    return quantile([r[k] for r in ok if r[k] is not None],p)
                count=sum(r["met"] for r in sub)
                yield dict(trial=trial,rate=rate,arm=arm,requests=len(sub),completed=len(ok),
                    followups=len(follow),overlap=sum(r["overlap"] for r in follow),
                    hits=sum(r["reused"]>0 for r in follow),reused=sum(r["reused"] for r in follow),
                    prefill=sum(r["prompt"]-r["reused"] for r in ok),duration_s=elapsed,
                    max_lag_ms=max(r["lag_ms"] for r in sub),wait_p95_ms=q("wait_ms"),
                    ttft_p50_ms=q("ttft_ms",50),ttft_p95_ms=q("ttft_ms"),ttft_p99_ms=q("ttft_ms",99),
                    tpot_p95_ms=q("tpot_ms"),e2e_p95_ms=q("e2e_ms"),met=count,goodput=count/elapsed,
                    tokens_s=sum(r["output"] for r in ok)/elapsed,
                    matched=sum(r["same_as_off"] is not None for r in ok),
                    identical=sum(r["same_as_off"]==1 for r in ok))


def render(data,out):
    rows,conditions,controls=data
    summary=list(summarize(rows))
    groups=defaultdict(list)
    for r in rows:
        if r["turns"]==5:
            groups[(r["rate"],r["arm"],r["group"])].append(r)
    by_size=[]
    for (rate,arm,size),g in sorted(groups.items()):
        paired=[r["saved_ms"] for r in g if r["saved_ms"] is not None]
        by_size.append(dict(rate=rate,arm=arm,sessions=size,n=len(g),
            hits=sum(r["reused"]>0 for r in g),overlap=sum(r["overlap"] for r in g),
            paired=len(paired),saved_median_ms=median(paired) if paired else None))
    out.mkdir(parents=True,exist_ok=True)
    for key,values in (("requests",rows),("conditions",conditions),("summary",summary),
                       ("sessions",by_size),("control",controls)):
        write_csv(out/(key+".csv"),values)
    template=Path(__file__).with_name("history.html").read_text(encoding="utf8")
    keys=("trial","rate","arm","index","session","turns","group","sent_ms","completed",
          "overlap","reused","prompt","ttft_ms","tpot_ms","wait_ms","e2e_ms","same_as_off")
    payload=json.dumps([{k:r[k] for k in keys} for r in rows],allow_nan=False,separators=(",",":"))
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf8",newline="\n")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true")
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data),args.output):
        if r["trial"]=="all":
            print("{rate} qps {arm}: {hits}/{followups} hits, {met}/{requests} within SLO, "
                  "P95 TTFT {ttft_p95_ms:.1f} ms, {goodput:.2f} good requests/s".format(**r))
