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


def experiment_plan(followups,first_trial):
    if not followups:
        if first_trial!=1:
            raise ValueError("--first-trial requires --followups")
        return [(trial,f"slots{n}",n) for trial,n in PLAN]
    if first_trial<1:
        raise ValueError("trial numbers start at 1")
    orders=(("open","serial"),("serial","open"))
    return [(trial,arm,8) for trial,order in enumerate(orders,first_trial) for arm in order]


def run(folder,*,followups=False,first_trial=1):
    plan=experiment_plan(followups,first_trial)
    folder.mkdir(parents=True,exist_ok=False)
    config=fingerprint()
    config.update(FOLLOWUP_CONFIG if followups else CONFIG)
    blocks=histories()
    for trial,arm,n in plan:
        with instance("fcfs",slots=n,engine_slots=8,prefix_tokens=4096,prefix_slots=8,
                      request_timing=True),ThreadPoolExecutor(WIDTH) as pool:
            m=metrics()
            if (m["slots"],m["engine_slots"],m["prefix_slots"],m["prefix_limit"],m["chunk_tokens"],
                m["step_token_budget"],m["kv_budget"],m["max_batch_tokens"],m["request_timing"],
                m["prefix_alignment"])!=(n,8,8,4096,64,0,8192,512,True,64):
                raise RuntimeError("unexpected width configuration")
            for p in (128,512):
                warm=[(str(i),"en"," z"*p+"\nWrite the integers from 1 to 100.") for i in range(8)]
                if burst(pool,warm,0,LIMIT)["counts"]["completed"]!=8:
                    raise RuntimeError("warm-up failed")
            gpu=device()
            print(trial,arm,gpu,flush=True)
            b=measure(pool,trial,6.0,blocks,serial=arm=="serial")
            if any(not s.get("ok") or "timing_v1" not in s for s in b["samples"]):
                raise RuntimeError("width experiment requires completed timed requests")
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
    args=cli.parse_args()
    run(args.output,followups=args.followups,first_trial=args.first_trial)
