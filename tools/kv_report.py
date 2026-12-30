"""Reproduce the fixed-budget sweep and the paired peak reservation comparison."""
import argparse
import json
from pathlib import Path

from admission_report import summarize
from kv_experiment import BUDGETS, PAIR, PEAK, PEAK_SEED, SWEEP, SWEEP_SEED
from mixed_report import rounded, write_csv
from scenario_report import conditions
from trace_collect import TARGET
from trace_report import read_trials

SWEEP_IDS = (
    "05a1b05672fc86a0154e90193914f97cdc4ab387c158d91067826659df835ef0",
    "129d27e9397cd608445227cb6345bdfb0333401314d263deac18d43ae9a20ff2",
    "102fe83ddf945990c09c4971454faf9a695ef716b92581733a5c3371fd429480",
)
PEAK_IDS = (
    "cb0ce0a911b1a90e658ec8df0697ba90d187e1707ed10431864121dc02d5de80",
    "9f41965694a197480d3b7d91d24882dd180488767182257d3ef28aaf76449e20",
    "4492cd0cd7df245882ce42215f68d63b47ba031182fc8c48f4fd658cda34ff4f",
    "bcf5b15f283d934b318730605c36bf533b836d9004d9ff1d38be9dadbbffb7fd",
)


def read(src,binary,peak):
    signatures = PEAK_IDS if peak else SWEEP_IDS
    schedule = PEAK if peak else SWEEP
    plan=[(t,f"{t}-{v}",p,b,signatures[t-1]) for t,v,p,b in schedule]
    return read_trials(src,binary,plan,PEAK_SEED if peak else SWEEP_SEED,capacity=True)


def summary(group):
    totals=[b["capacity"] for b in group]
    def add(k):
        return sum(c[k] for c in totals)
    rounds=add("rounds")
    return dict(**summarize(group),rounds=rounds,total_rounds=add("total_rounds"),
                extra_starts=add("extra_starts"),over_rounds=add("over_rounds"),
                mean_slots=add("slot_rounds")/rounds,mean_reserved=add("reserved_rounds")/rounds,
                mean_positions=add("written_rounds")/rounds,**{
                    k:max(c[k] for c in totals) for k in ("max_full","max_reserved","max_positions")})


def compare(group, variant):
    by_id={(j["trial"],j["index"]):j for j in group}
    right={(j["trial"],j["index"]):j for j in variant}
    if not by_id or by_id.keys()!=right.keys() or len(by_id)!=len(group) or len(group)!=len(variant):
        raise ValueError("incomplete pairs")
    def good(r):
        return not r["expired"] and r["ttft_ms"]<=TARGET
    pairs=[(good(row),good(right[key])) for key,row in by_id.items()]
    return dict(n=len(pairs),both=pairs.count((True,True)),neither=pairs.count((False,False)),
                gained=pairs.count((False,True)),lost=pairs.count((True,False)))


def render(jobs,records,out,peak):
    summaries,pairs=[],[]
    keys=PAIR if peak else BUDGETS
    for trial in (*sorted({b["trial"] for b in records}),"all"):
        for key in keys:
            p,b=(key,640) if peak else ("adaptive-turn",key)
            group=[r for r in records if trial in ("all",r["trial"]) and
                   (r["policy"],r["config"]["budget"])==(p,b)]
            summaries.append(dict(trial=trial,variant=key,policy=p,budget=b,**summary(group)))
            if key==keys[0]:
                continue
            for cap in (32,96,256,"all"):
                def subset(k):
                    return [r for r in jobs if trial in ("all",r["trial"]) and
                            cap in ("all",r["limit"]) and r["policy" if peak else "budget"]==k]
                pairs.append(dict(trial=trial,variant=key,cap=cap,**compare(subset(keys[0]),subset(key))))
    env=conditions(records)
    for r,b in zip(env,records,strict=True):
        r.update(policy=b["policy"],budget=b["config"]["budget"])
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("summary",summaries),("paired",pairs),("conditions",env),("requests",jobs)):
        write_csv(out/(name+".csv"),rows)
    template=Path(__file__).with_name("capacity.html").read_text(encoding="utf8")
    payload=json.dumps(dict(peak=peak,summary=list(map(rounded,summaries)),pairs=pairs),
                       separators=(",",":"),allow_nan=False)
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf8",newline="\n")
    return summaries


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--peak",action="store_true")
    cli.add_argument("--replay",type=Path,default=Path("build-cpu/dispatch_replay"))
    args=cli.parse_args()
    for row in render(*read(args.source,args.replay,args.peak),args.output,args.peak):
        if row["trial"]=="all":
            print("{variant} {on_time}/{sent} timely, {completed} complete, {extra_starts} overlapping starts".format(**row))
