"""Repeat the history workload with explicit server-side first-text phases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from admission import fingerprint
from compare import instance, metrics
from dialogue import burst
from history_load import ARMS,CONFIG as HISTORY_CONFIG,LIMIT,PLAN as HISTORY_PLAN,WIDTH,histories,measure,name
from serving import device

PLAN=[(t,a,r) for t,a,r in HISTORY_PLAN if a!="pool4"]
CONFIG=dict(HISTORY_CONFIG,workload="history-timing-v1",request_timing=True)


def run(folder):
    folder.mkdir(parents=True,exist_ok=False)
    config=fingerprint()
    config.update(CONFIG)
    blocks=histories()
    for trial,arm,rate in PLAN:
        limit,slots=ARMS[arm]
        with instance("fcfs",engine_slots=8,prefix_tokens=limit,prefix_slots=slots,
                      request_timing=True),ThreadPoolExecutor(WIDTH) as pool:
            m=metrics()
            if (m["slots"],m["engine_slots"],m["prefix_slots"],m["prefix_limit"],m["chunk_tokens"],
                m["step_token_budget"],m["kv_budget"],m["max_batch_tokens"],m["request_timing"],
                m["prefix_alignment"])!=(4,8,slots,limit,64,0,8192,512,True,64 if limit else 1):
                raise RuntimeError("unexpected diagnostic configuration")
            for n in (128,512):
                warm=[(str(i),"en"," z"*n+"\nWrite the integers from 1 to 100.") for i in range(4)]
                if burst(pool,warm,0,LIMIT)["counts"]["completed"]!=4:
                    raise RuntimeError("warm-up failed")
            gpu=device()
            print(trial,arm,rate,gpu,flush=True)
            b=measure(pool,trial,rate,blocks)
            if any(not s.get("ok") or "timing_v1" not in s for s in b["samples"]):
                raise RuntimeError("diagnostic workload requires completed requests with timing")
            print("done",b["counters"],flush=True)
        row=dict(config=config,trial=trial,arm=arm,rate=rate,gpu=gpu,**b)
        with (folder/name(trial,arm,rate)).open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
