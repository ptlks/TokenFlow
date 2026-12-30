"""Compare identical planned arrivals even when the client waits for a reply."""
import argparse
import json
from pathlib import Path
from statistics import mean,median

from dashboard import quantile
from history_load import TARGET_TPOT,TARGET_TTFT
from mixed_report import write_csv
from slot_report import require
import width_report

ARMS=("open","serial")


def account(row,prior=None):
    # All durations are referenced to the original (open-loop) target.
    held=0.
    if row["arm"]=="serial" and prior is not None:
        held=max(0.,prior["sent_ms"]+prior["e2e_ms"]-row["planned_ms"])
    extra=row["lag_ms"]-held
    require(-1e-6<=extra<1000,"invalid client delay")
    row["held_ms"]=held
    row["send_overhead_ms"]=extra
    row["planned_ttft_ms"]=row["lag_ms"]+row["ttft_ms"]
    row["planned_e2e_ms"]=row["lag_ms"]+row["e2e_ms"]
    row["planned_met"]=int(row["planned_ttft_ms"]<=TARGET_TTFT and row["tpot_ms"]<=TARGET_TPOT)
    require(row["planned_met"]<=row["met"],"unexpected SLO gain from adding lag")


def read(folder,*,verify_data=False,first_trial=1):
    rows,conditions=width_report.read(folder,verify_data=verify_data,followups=True,first_trial=first_trial)
    firsts={}
    pairs={}
    for r in rows:
        key=(r["trial"],r["arm"],r["session"])
        if r["turns"]==3:
            firsts[key]=r
            account(r)
        else:
            account(r,firsts[key])
        pairs.setdefault((r["trial"],r["index"]),{})[r["arm"]]=r
    paired=[]
    for key,arms in sorted(pairs.items()):
        require(set(arms)==set(ARMS),"incomplete comparison")
        a,b=arms["open"],arms["serial"]
        require(all(a[k]==b[k] for k in ("trial","index","session","turns","prompt","planned_ms")),
                "mismatched follow-up schedules")
        paired.append(dict(trial=a["trial"],index=a["index"],session=a["session"],turns=a["turns"],
            prompt=a["prompt"],planned_ms=a["planned_ms"],open_reused=a["reused"],serial_reused=b["reused"],
            held_ms=b["held_ms"],open_lag_ms=a["lag_ms"],serial_lag_ms=b["lag_ms"],
            open_ttft_ms=a["ttft_ms"],serial_ttft_ms=b["ttft_ms"],
            open_planned_ttft_ms=a["planned_ttft_ms"],serial_planned_ttft_ms=b["planned_ttft_ms"],
            saved_ms=a["planned_ttft_ms"]-b["planned_ttft_ms"],
            open_tpot_ms=a["tpot_ms"],serial_tpot_ms=b["tpot_ms"],
            open_met=a["planned_met"],serial_met=b["planned_met"]))
    return rows,conditions,paired


def summarize(rows):
    schedules=sorted({r["trial"] for r in rows})
    for trial in (*schedules,"all"):
        trials=schedules if trial=="all" else (trial,)
        for arm in ARMS:
            all_rows=[r for r in rows if r["trial"] in trials and r["arm"]==arm]
            # One clock per replay. Never add the idle gap between separate runs.
            elapsed=sum(max(r["planned_ms"]+r["planned_e2e_ms"] for r in all_rows if r["trial"]==t)
                        -min(r["planned_ms"] for r in all_rows if r["trial"]==t) for t in trials)/1000
            for scope,turns in (("all",None),("initial",3),("followup",5)):
                g=[r for r in all_rows if turns is None or r["turns"]==turns]
                def q(k):
                    return quantile([r[k] for r in g],95)
                met=sum(r["planned_met"] for r in g)
                yield dict(trial=trial,arm=arm,scope=scope,n=len(g),hits=sum(r["reused"]>0 for r in g),
                    overlap=sum(r["overlap"] for r in g),delayed=sum(r["held_ms"]>0 for r in g),
                    held_mean_ms=mean(r["held_ms"] for r in g),held_p95_ms=q("held_ms"),
                    max_send_overhead_ms=max(r["send_overhead_ms"] for r in g),
                    prefill=sum(r["prefill_tokens"] for r in g),
                    sent_ttft_p95_ms=q("ttft_ms"),planned_ttft_p95_ms=q("planned_ttft_ms"),
                    planned_ttft_median_ms=median(r["planned_ttft_ms"] for r in g),
                    tpot_p95_ms=q("tpot_ms"),planned_e2e_p95_ms=q("planned_e2e_ms"),
                    sent_met=sum(r["met"] for r in g),planned_met=met,
                    duration_s=elapsed,goodput=met/elapsed if scope=="all" else None)


def render(data,out):
    rows,conditions,paired=data
    stats=list(summarize(rows))
    out.mkdir(parents=True,exist_ok=True)
    for key,values in (("requests",rows),("conditions",conditions),("summary",stats),("paired",paired)):
        write_csv(out/(key+".csv"),values)
    template=Path(__file__).with_name("followup.html").read_text(encoding="utf8")
    page=template.replace("/*DATA*/",json.dumps(paired,allow_nan=False,separators=(",",":")))
    (out/"index.html").write_text(page,encoding="utf8",newline="\n")
    return stats


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true")
    cli.add_argument("--first-trial",type=int,default=1)
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data,first_trial=args.first_trial),args.output):
        if r["trial"]=="all":
            print("{arm} {scope}: from send {sent_ttft_p95_ms:.1f} ms, from plan "
                  "{planned_ttft_p95_ms:.1f} ms, met {planned_met}/{n}".format(**r))
