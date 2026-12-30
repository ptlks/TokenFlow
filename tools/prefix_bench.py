"""Compare the same three- and five-turn OASST1 histories with and without idle KV reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from admission import fingerprint
from compare import instance, metrics
from dialogue import request
from multiturn import candidates, count, select, TOKENIZER
from serving import device

PLAN=((1,"off"),(1,"on"),(2,"on"),(2,"off"))
ALIGNED_PLAN=((1,"off"),(1,"on"),(1,"aligned"),(2,"aligned"),(2,"on"),(2,"off"))
STAGES=("initial","followup","repeat","other")
N=12
LIMIT=24
CACHE=2048
CONFIG=dict(workload="history-v1",policy="fcfs",limit=LIMIT,cache=CACHE,stages=list(STAGES))
ALIGNED_CONFIG=dict(CONFIG,workload="history-v2",alignment=64)
COUNTERS=("prefill_tokens","decode_tokens","completed","cancelled","rejected","write_overflows",
          "prefix_hits","prefix_lookups","reused_prompt_tokens","prefix_evictions","prefix_fallbacks")


def histories():
    pool=candidates()
    # Hold out every tree used in the four-arm allocation comparison.
    earlier={item[0] for block in select(12,pool) for item,n in block}
    skip={tree for tree,item,n in pool if item[0] in earlier}
    eligible=[(tree,item,n) for tree,item,n in pool if len(item[2])==5 and 512<=n<=1024]
    lengths=count([item[2][:3] for tree,item,n in eligible])
    picked=[]
    for (tree,item,n),length in zip(eligible,lengths,strict=True):
        if tree not in skip and 256<=length<n:
            picked.append((item,length,n))
            skip.add(tree)
            if len(picked)==2*N:
                return picked
    raise ValueError("not enough five-turn histories")


def idle():
    for _ in range(400):
        m=metrics()
        if not any(m[k] for k in ("active","queued","outstanding","positions","reserved","pending_frames")):
            return m
        time.sleep(.005)
    raise RuntimeError("unfinished response")


def measure(item,first_size,size,index):
    uid,lang,messages=item
    for i,stage in enumerate(STAGES):
        turns=messages if i else messages[:3]
        key=f"session-{index}" if stage!="other" else f"other-{index}"
        before=idle()
        result=request((uid,lang,turns),index,time.monotonic(),LIMIT,cache_key=key,verify_output=True)
        after=idle()
        if not result.get("ok") or result["prompt"]!=(size if i else first_size):
            raise RuntimeError(f"failed request {index} {stage}")
        yield dict(stage=stage,**result,idle=after["idle_prefix_tokens"],
                   counters={k:after[k]-before[k] for k in COUNTERS})


def run(path,legacy=False):
    path.mkdir(parents=True,exist_ok=False)
    config={k:v for k,v in fingerprint().items() if k!="seed"}
    config.update(CONFIG if legacy else ALIGNED_CONFIG)
    with TOKENIZER.open("rb") as f:
        config["tokenizer_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    blocks=histories()
    for trial,mode in (PLAN if legacy else ALIGNED_PLAN):
        cap=0 if mode=="off" else CACHE
        with instance("fcfs",prefix_tokens=cap,prefix_align=(mode=="aligned")):
            m=idle()
            if (m["prefix_limit"]!=cap or m["chunk_tokens"]!=64 or m["step_token_budget"] or
                    m["prefix_alignment"]!=(64 if mode=="aligned" else 1)):
                raise RuntimeError("wrong engine configuration")
            for n in (32,256,640,800):
                warm=request(("warm","en"," z"*n+"\nWrite the numbers from 1 to 100."),0,time.monotonic(),LIMIT)
                if not warm.get("ok") or idle()["idle_prefix_tokens"]:
                    raise RuntimeError("unkeyed warm-up unexpectedly cached or failed")
            gpu=device()
            print(trial,mode,gpu,flush=True)
            rows=[]
            for idx in range((trial-1)*N,trial*N):
                group=list(measure(*blocks[idx],idx))
                rows.extend(group)
                print(trial,mode,idx,[s.get("reused_prompt_tokens",0) for s in group],
                      [round(s["ttft_ms"]) for s in group],flush=True)
            data=dict(trial=trial,mode=mode,gpu=gpu,config=config,samples=rows)
        with (path/f"{trial}-{mode}.jsonl").open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--legacy",action="store_true",help="run only cold and unaligned configurations")
    args=cli.parse_args()
    run(args.output,args.legacy)
