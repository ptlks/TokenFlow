"""Three-arm test: interrupt two steady decoders with periodic long prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from admission import fingerprint
from compare import instance,metrics
from dialogue import request,burst
from serving import device

MODES=("whole","fixed","shared")
PLAN=[(t,mode) for t,order in ((1,MODES),(2,MODES[::-1])) for mode in order]
WARM=4
REPEAT=3
INJECTIONS=(0.55,2.05,3.55)
DECODE_LIMIT=512
PROMPT_LIMIT=24
# Exactly two initial decoders. Each later pair shares its release time.
OFFSETS=(0.,0.,*(at for at in INJECTIONS for _ in range(2)))


def inputs():
    for i in range(2):
        text=f"List all the integers from {1+i} to 1000, writing each integer in order, separated by commas."
        yield (f"decode-{i}","en",text),DECODE_LIMIT
    for i in range(2*len(INJECTIONS)):
        text=(" x" if i%2==0 else " y")*768+"\nAnswer with just the repeated letter."
        yield (f"input-{i}","en",text),PROMPT_LIMIT


def measure(pool,items=None,offsets=OFFSETS):
    before=metrics()
    if before["outstanding"]:
        raise RuntimeError("busy server")
    start=time.monotonic()+.15
    jobs=[pool.submit(request,item,i,start+offset,cap,measure_chunks=True)
          for i,((item,cap),offset) in enumerate(zip(inputs() if items is None else items,offsets,strict=True))]
    samples=[j.result() for j in jobs]
    for _ in range(200):
        end=metrics()
        if not (end["outstanding"] or end["pending_frames"] or end["active"] or end["reserved"]):
            break
        time.sleep(.005)
    else:
        raise RuntimeError("unfinished streams")
    counters={key:end[key]-before[key] for key in ("steps","tokens","completed","cancelled",
            "rejected","write_overflows","prefill_tokens","decode_tokens")}
    if counters["completed"]!=len(samples) or not all(s.get("ok") for s in samples):
        raise RuntimeError("stream error")
    return dict(samples=samples,counts=counters)


def run(path):
    path.mkdir(parents=True,exist_ok=False)
    cfg=dict(fingerprint(),workload="periodic-pairs-v1",max_batch=8192,microbatch=2048,
             offsets_s=OFFSETS,decode_limit=DECODE_LIMIT,prompt_limit=PROMPT_LIMIT)
    for trial,mode in PLAN:
        tag=f"{trial}-{mode}"
        raw=path/(tag+".steps.part")
        budget=64 if mode=="shared" else 0
        with instance("fcfs",step_tokens=budget,profile=raw,prefill_test=mode), ThreadPoolExecutor(8) as pool:
            m=metrics()
            if (m["step_token_budget"],m["slots"],m["max_batch_tokens"],m["profiling"],
                m["prefill_test"],m["kv_budget"])!=(budget,4,8192,True,mode,8192):
                raise RuntimeError("stale binary")
            warm=[(str(i),"en"," z"*384+"\nCount from 1 to 100.") for i in range(WARM)]
            b=burst(pool,warm,0,24)
            if b["counts"]["completed"]!=WARM:
                raise RuntimeError("warm-up failed")
            batches=[]
            gpu=device()
            print(tag,gpu,flush=True)
            for rep in range(REPEAT):
                batch=measure(pool)
                batches.append(dict(rep=rep,**batch))
                print(tag,rep,batch["counts"]["steps"],[s["tokens"] for s in batch["samples"]],flush=True)
        data=raw.read_bytes()
        if not data.splitlines()[-1].startswith(b"Z "):
            raise ValueError("missing profile trailer")
        result=dict(config=cfg,trial=trial,mode=mode,gpu=gpu,bursts=batches,
                    steps_sha256=hashlib.sha256(data).hexdigest())
        with (path/(tag+".jsonl")).open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)
        raw.rename(path/(tag+".steps"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
