"""Vary active sequence count with the same eight-ID cache and KV allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from admission import fingerprint
from compare import instance,metrics
from dialogue import burst
from history_load import CONFIG as HISTORY_CONFIG,LIMIT,WIDTH,histories,measure,name
from serving import device

COUNTS=(4,6,8)
PLAN=[(trial,n) for trial,order in ((1,COUNTS),(2,COUNTS[::-1])) for n in order]
CONFIG=dict(HISTORY_CONFIG,workload="history-width-v1",request_timing=True,
            slots="variable",rate=6.0,cache=4096)
FOLLOWUP_CONFIG=dict(CONFIG,workload="history-followup-v1",slots=8)
DEFER_WORKLOAD="history-prefix-defer-v1"


def experiment_plan(followups,first_trial):
    if not followups:
        if first_trial!=1:
            raise ValueError("--first-trial requires --followups")
        return [(trial,f"slots{n}",n) for trial,n in PLAN]
    if first_trial<1:
        raise ValueError("trial numbers start at 1")
    orders=(("open","serial"),("serial","open"))
    return [(trial,arm,8) for trial,order in enumerate(orders,first_trial) for arm in order]


def defer_plan(defer_ms):
    if type(defer_ms) is not int or not 1<=defer_ms<=1000:
        raise ValueError("--prefix-defer-ms must be an integer in 1..1000")
    defer_arm=f"defer{defer_ms}"
    orders=(("open","serial",defer_arm),
            (defer_arm,"serial","open"),
            ("serial",defer_arm,"open"),
            ("open",defer_arm,"serial"))
    return [(trial,arm,8) for trial,order in enumerate(orders,1) for arm in order]


def run(folder,*,followups=False,first_trial=1,prefix_defer_ms=None,prefix_defer_v2=False):
    if prefix_defer_v2 and prefix_defer_ms is None:
        raise ValueError("--prefix-defer-v2 requires --prefix-defer-ms")
    if prefix_defer_ms is not None:
        if followups or first_trial!=1:
            raise ValueError("--prefix-defer-ms conflicts with --followups and --first-trial")
        plan=defer_plan(prefix_defer_ms)
        settings=dict(FOLLOWUP_CONFIG,workload=DEFER_WORKLOAD,prefix_defer_ms=prefix_defer_ms)
        if prefix_defer_v2:
            settings["prefix_defer_v2"]=True
    else:
        plan=experiment_plan(followups,first_trial)
        settings=FOLLOWUP_CONFIG if followups else CONFIG
    folder.mkdir(parents=True,exist_ok=False)
    config=fingerprint()
    config.update(settings)
    blocks=histories()
    defer_arm=f"defer{prefix_defer_ms}" if prefix_defer_ms is not None else None
    for trial,arm,n in plan:
        expected_defer=prefix_defer_ms if arm==defer_arm else 0
        expected_v2=bool(prefix_defer_v2 and arm==defer_arm)
        with instance("fcfs",slots=n,engine_slots=8,prefix_tokens=4096,prefix_slots=8,
                      request_timing=True,prefix_defer_ms=expected_defer,
                      prefix_defer_v2=expected_v2),ThreadPoolExecutor(WIDTH) as pool:
            m=metrics()
            if (m["slots"],m["engine_slots"],m["prefix_slots"],m["prefix_limit"],m["chunk_tokens"],
                m["step_token_budget"],m["kv_budget"],m["max_batch_tokens"],m["request_timing"],
                m["prefix_alignment"],m["prefix_defer_ms"],m["prefix_defer_v2"])!=(
                    n,8,8,4096,64,0,8192,512,True,64,expected_defer,expected_v2):
                raise RuntimeError("unexpected width configuration")
            for p in (128,512):
                warm=[(str(i),"en"," z"*p+"\nWrite the integers from 1 to 100.") for i in range(8)]
                if burst(pool,warm,0,LIMIT)["counts"]["completed"]!=8:
                    raise RuntimeError("warm-up failed")
            gpu=device()
            print(trial,arm,gpu,flush=True)
            b=measure(pool,trial,6.0,blocks,serial=arm=="serial",
                      include_defer=prefix_defer_ms is not None)
            if any(not s.get("ok") or "timing_v1" not in s for s in b["samples"]):
                raise RuntimeError("width experiment requires completed timed requests")
            if prefix_defer_ms is not None and any(
                    ("prefix_defer_v1" in s)!=(arm==defer_arm) for s in b["samples"]):
                raise RuntimeError("unexpected prefix_defer_v1 event")
            print("done",b["counters"],flush=True)
        row=dict(config=config,trial=trial,arm=arm,slots=n,rate=6.0,gpu=gpu,**b)
        with (folder/name(trial,arm,6.0)).open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--followups",action="store_true",
                     help="hold width at eight and vary whether each follow-up waits for its previous reply")
    cli.add_argument("--first-trial",type=int,default=1,help="first of two consecutive follow-up schedule seeds")
    cli.add_argument("--prefix-defer-ms",type=int,
                     help="run the balanced open/serial/defer three-arm experiment with this server defer cap (1..1000)")
    cli.add_argument("--prefix-defer-v2",action="store_true",
                     help="enable congestion-aware v2 deferral on the defer arm (requires --prefix-defer-ms)")
    args=cli.parse_args()
    if args.prefix_defer_v2 and args.prefix_defer_ms is None:
        cli.error("--prefix-defer-v2 requires --prefix-defer-ms")
    if args.prefix_defer_ms is not None:
        if args.followups:
            cli.error("--prefix-defer-ms conflicts with --followups")
        if args.first_trial!=1:
            cli.error("--prefix-defer-ms conflicts with --first-trial")
        try:
            defer_plan(args.prefix_defer_ms)
        except ValueError as error:
            cli.error(str(error))
    run(args.output,followups=args.followups,first_trial=args.first_trial,
        prefix_defer_ms=args.prefix_defer_ms,prefix_defer_v2=args.prefix_defer_v2)
