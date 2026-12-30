"""Jointly compare admission wait, decode rate and cache retention as active width changes."""
import argparse
import json
from pathlib import Path
from statistics import mean

from dashboard import quantile
from dialogue import DIGEST
from history_report import duration
from history_load import TARGET_TPOT,TARGET_TTFT,histories,name
from mixed_report import MODEL_SHA,write_csv
from slot_report import require
from timing_report import slowest,timed_batch
from width_load import CONFIG,COUNTS,PLAN


def read(folder,*,verify_data=False):
    source=histories() if verify_data else None
    rows,conditions=[],[]
    reference={}
    stamp=None
    for trial,n in PLAN:
        b=json.loads((folder/name(trial,f"slots{n}",6.0)).read_text(encoding="utf8"))
        c,gpu=b["config"],b["gpu"]
        key=(c,gpu["name"],gpu["driver_version"])
        if stamp is None:stamp=key
        require(stamp==key and all(c[k]==v for k,v in CONFIG.items()) and
                c["qwen.gguf"]==MODEL_SHA and c["data_sha256"]==DIGEST and c["budget"]==8192 and
                c["backend"]=="b13689" and len(c["tokenflow"])==64 and
                (b["trial"],b["arm"],b["rate"],b["slots"])==(trial,f"slots{n}",6.0,n),
                "width setup changed")
        batch=timed_batch(b,source,reference,n,prefix_limit=CONFIG["cache"])
        require(all(r["output"]>=2 for r in batch),"TPOT requires at least two visible tokens")
        rows.extend(dict(**r,slots=n) for r in batch)
        steps=b["counters"]["steps"]
        participants=sum(r["prefill_rounds"]+r["decode_rounds"] for r in batch)
        conditions.append(dict(trial=trial,slots=n,**gpu,steps=steps,mean_active=participants/steps,
                idle=b["final_idle"],evictions=b["counters"]["prefix_evictions"],
                peak_reserved=b["peak_reserved"],max_lag_ms=max(r["lag_ms"] for r in batch)))
    return rows,conditions


def summarize(rows):
    for trial in (1,2,"all"):
        for n in COUNTS:
            group=[r for r in rows if r["slots"]==n and trial in ("all",r["trial"])]
            elapsed=sum(duration([r for r in group if r["trial"]==t]) for t in sorted({r["trial"] for r in group}))
            def q(key,p=95):
                return quantile([r[key] for r in group],p)
            met=sum(r["met"] for r in group)
            late_first=sum(r["ttft_ms"]>TARGET_TTFT for r in group)
            late_decode=sum(r["tpot_ms"]>TARGET_TPOT for r in group)
            tail=slowest(group)
            yield dict(trial=trial,slots=n,n=len(group),followups=sum(r["turns"]==5 for r in group),
                hits=sum(r["reused"]>0 for r in group),
                reused=sum(r["reused"] for r in group),input_evaluated=sum(r["prefill_tokens"] for r in group),
                wait_p95_ms=q("wait_ms"),ttft_p50_ms=q("ttft_ms",50),ttft_p95_ms=q("ttft_ms"),
                tpot_p50_ms=q("tpot_ms",50),tpot_p95_ms=q("tpot_ms"),e2e_p95_ms=q("e2e_ms"),
                met=met,late_first=late_first,late_decode=late_decode,
                both_late=sum(r["ttft_ms"]>TARGET_TTFT and r["tpot_ms"]>TARGET_TPOT for r in group),
                duration_s=elapsed,goodput=met/elapsed,tokens_s=sum(r["output"] for r in group)/elapsed,
                queue_mean_ms=mean(r["queue_ms"] for r in group),
                first_text_service_mean_ms=mean(r["first_text_service_ms"] for r in group),
                slow_n=len(tail),slow_queue_mean_ms=mean(r["queue_ms"] for r in tail),
                slow_first_text_service_mean_ms=mean(r["first_text_service_ms"] for r in tail))


def render(data,out):
    rows,conditions=data
    summary=list(summarize(rows))
    out.mkdir(parents=True,exist_ok=True)
    for key,values in (("requests",rows),("conditions",conditions),("summary",summary)):
        write_csv(out/(key+".csv"),values)
    keys=("trial","slots","index","session","turns","prompt","reused","sent_ms",
          "ttft_ms","tpot_ms","e2e_ms","queue_ms","first_text_service_ms","output")
    payload=json.dumps([{k:r[k] for k in keys} for r in rows],allow_nan=False,separators=(",",":"))
    template=Path(__file__).with_name("width.html").read_text(encoding="utf8")
    page=template.replace("/*DATA*/",payload).replace("/*TTFT*/",str(TARGET_TTFT)).replace("/*TPOT*/",str(TARGET_TPOT))
    (out/"index.html").write_text(page,encoding="utf8",newline="\n")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true")
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data),args.output):
        if r["trial"]=="all":
            print("{slots} slots: first P95 {ttft_p95_ms:.1f}, TPOT P95 {tpot_p95_ms:.1f}, "
                  "met {met}/{n}, goodput {goodput:.2f}/s".format(**r))
