"""Open-loop Poisson replay of real histories, varying only idle sequence capacity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

from admission import fingerprint
from compare import instance,metrics
from dialogue import request,burst
from prefix_bench import COUNTERS,LIMIT,histories,idle
from serving import device

SEED=20261231
SIZES=(1,2,4,5,6,6)
RATES=(2.5,6.0)
ARMS={"off":(0,4),"pool4":(4096,4),"pool8":(4096,8)}
ORDERS=(("off","pool4","pool8"),("pool8","pool4","off"))
PLAN=[(trial,arm,rate) for trial,order in enumerate(ORDERS,1)
      for i,arm in enumerate(order) for rate in (RATES if (trial+i)%2 else RATES[::-1])]
WIDTH=sum(SIZES)*2
TARGET_TTFT=500
TARGET_TPOT=25
CONFIG=dict(workload="history-poisson-v1",seed=SEED,sizes=list(SIZES),policy="fcfs",
            limit=LIMIT,engine_slots=8,batch=512,ttft_ms=TARGET_TTFT,tpot_ms=TARGET_TPOT)
DEFER_COUNTERS=("prefix_deferred","prefix_defer_timeout","prefix_defer_completed",
                "prefix_defer_hits","prefix_defer_cancelled","prefix_defer_over_cap",
                "prefix_defer_low_gain","prefix_defer_revised")


def schedule(trial,rate):
    # Pair the same inter-arrival draws at both rates. Reuse the entire trace
    # across policies, including the relative order of simultaneous sessions.
    clock=random.Random(SEED+trial)
    rng=random.Random(SEED*2+trial)
    ids=list(range(sum(SIZES)))
    rng.shuffle(ids)
    sizes=list(SIZES)
    rng.shuffle(sizes)
    at=0.
    pos=0
    for n in sizes:
        sessions=ids[pos:pos+n]
        pos+=n
        for turns in (3,5):
            for session in sessions:
                yield session,turns,n,at
                at+=clock.expovariate(rate)


def name(trial,arm,rate):
    return f"{trial}-{arm}-{rate:g}.jsonl"


def _send_after(previous,*args,**kwargs):
    # Keep the original target: lag_ms must include any intentional deferral.
    if not previous.result().get("ok"):
        raise RuntimeError("previous turn failed")
    return request(*args,**kwargs)


def measure(pool,trial,rate,blocks,*,serial=False,include_defer=False):
    before=idle()
    if before["idle_prefix_tokens"]:
        raise RuntimeError("prefixes left from warm-up")
    if include_defer and before["prefix_defer_active"]:
        raise RuntimeError("prefix defer left from previous run")
    start=time.monotonic()+.25
    jobs=[]
    first={}
    timings=list(schedule(trial,rate))
    for i,(session,turns,n,offset) in enumerate(timings):
        (uid,lang,text),_,_=blocks[session]
        submit=(_send_after,first[session]) if serial and turns==5 else (request,)
        jobs.append(pool.submit(*submit,(uid,lang,text[:turns]),i,start+offset,LIMIT,
                                cache_key=f"client-{session}",verify_output=True))
        if turns==3:
            first[session]=jobs[-1]
    rows=[]
    for job,(session,turns,n,offset) in zip(jobs,timings,strict=True):
        r=job.result()
        if not r.get("ok") and r.get("status")!=429:
            raise RuntimeError(f"failed stream {r['index']}")
        if r.get("ok") and r["prompt"]!=blocks[session][1 if turns==3 else 2]:
            raise RuntimeError("tokenized history length changed")
        rows.append(dict(**r,session=session,turns=turns,group=n,at_ms=offset*1000))
    after=idle()
    delta={k:after[k]-before[k] for k in (*COUNTERS,"tokens","queue_full","steps")}
    result=dict(samples=rows,counters=delta,final_idle=after["idle_prefix_tokens"],
                peak_reserved=after["peak_reserved"])
    if include_defer:
        if after["prefix_defer_active"]:
            raise RuntimeError("prefix defer still active")
        result["defer_counters"]={k:after[k]-before[k] for k in DEFER_COUNTERS}
    return result


def run(path,control=False):
    path.mkdir(parents=True,exist_ok=False)
    cfg=fingerprint()
    cfg.update(CONFIG)
    blocks=histories()
    for trial,arm,rate in PLAN:
        if control and arm!="off":
            continue
        limit,slots=ARMS[arm]
        with instance("fcfs",engine_slots=8,prefix_tokens=limit,prefix_slots=slots),ThreadPoolExecutor(WIDTH) as pool:
            m=metrics()
            if (m["slots"],m["engine_slots"],m["prefix_slots"],m["prefix_limit"],m["chunk_tokens"],
                m["step_token_budget"],m["kv_budget"],m["max_batch_tokens"],m["prefix_alignment"])!=(
                    4,8,slots,limit,64,0,8192,512,64 if limit else 1):
                raise RuntimeError("wrong engine configuration")
            for n in (128,512):
                warm=[(str(i),"en"," z"*n+"\nWrite the integers from 1 to 100.") for i in range(4)]
                if burst(pool,warm,0,LIMIT)["counts"]["completed"]!=4:
                    raise RuntimeError("warm-up failed")
            gpu=device()
            print(trial,arm,rate,gpu,flush=True)
            b=measure(pool,trial,rate,blocks)
            print("done",b["counters"],flush=True)
        row=dict(config=cfg,trial=trial,arm=arm,rate=rate,gpu=gpu,**b)
        with (path/name(trial,arm,rate)).open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--control",action="store_true",help="repeat only the uncached runs with the same schedules")
    args=cli.parse_args()
    run(args.output,args.control)
