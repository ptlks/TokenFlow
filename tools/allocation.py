"""Cross fixed per-request caps with one shared budget on a matched arrival plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from admission import fingerprint
from compare import instance, metrics
from dialogue import burst
import multiturn
from prefill import inputs, measure, WARM, DECODE_LIMIT
from serving import device

# Each arm runs once in each position. Each ordered pair of distinct arms
# occurs exactly once as neighbors within a block.
ARMS={"fixed64":(64,0),"fixed31":(31,0),"fixed32":(32,0),"shared64":(64,64)}
ORDERS=tuple(tuple(list(ARMS)[(i+k)%4] for k in (0,1,3,2)) for i in range(4))
PLAN=[(trial,arm) for trial,order in enumerate(ORDERS,1) for arm in order]
SHAPES=("pair","solo","mixed")
AT_MS=(500,1750,3000)
WINDOW_MS=1000
LIMIT=12
N=7
FAMILIES=("synthetic","oasst")
CONFIG=dict(workload="allocation-v1",shapes=list(SHAPES),at_ms=list(AT_MS),
            window_ms=WINDOW_MS,limit=LIMIT,decode_limit=DECODE_LIMIT,
            policy="fcfs",max_batch=8192,microbatch=2048)


def episodes(trial):
    # Balance early versus late positions of both data sources.
    for rep in range(3):
        order=FAMILIES if (trial+rep)%2 else FAMILIES[::-1]
        for family in order:
            yield family,rep


def layout(rep):
    groups={"pair":(0,1),"solo":(2,),"mixed":(3,4)}
    for offset,shape in zip(AT_MS,SHAPES[rep:]+SHAPES[:rep],strict=True):
        yield offset,shape,groups[shape]


def synthetic():
    for j in range(5):
        length=112 if j==4 else 784
        text=(" x" if j%2==0 else " y")*(length-16)+"\nAnswer with just the repeated letter."
        yield (f"input-{j}","en",text),length


def prepare(questions,rep):
    tasks=list(inputs())[:2]
    offsets=[0.,0.]
    sizes=[32,32]
    for at,_,indices in layout(rep):
        for i in indices:
            item,n=questions[i]
            tasks.append((item,LIMIT))
            offsets.append(at/1000)
            sizes.append(n)
    return tasks,offsets,sizes


def run_one(path,trial,arm,config,blocks):
    name=f"{trial}-{arm}"
    tmp=path/(name+".steps.part")
    chunk,step=ARMS[arm]
    batches=[]
    with instance("fcfs",step_tokens=step,profile=tmp,prefill_test="allocation",
                  chunk_tokens=chunk), ThreadPoolExecutor(N) as pool:
        m=metrics()
        if (m["step_token_budget"],m["chunk_tokens"],m["slots"],m["max_batch_tokens"],
            m["profiling"],m["prefill_test"],m["kv_budget"])!=(step,chunk,4,8192,True,"allocation",8192):
            raise RuntimeError("unexpected configuration")
        warm=[(str(i),"en"," z"*384+"\nCount from 1 to 100.") for i in range(WARM)]
        b=burst(pool,warm,0,24)
        if b["counts"]["completed"]!=WARM:
            raise RuntimeError("warm-up failed")
        gpu=device()
        print(name,gpu,flush=True)
        for family,rep in episodes(trial):
            questions=list(synthetic()) if family=="synthetic" else blocks[(trial-1)*3+rep]
            tasks,offsets,sizes=prepare(questions,rep)
            batch=measure(pool,tasks,offsets)
            samples=batch["samples"]
            if [s["prompt"] for s in samples]!=sizes:
                raise RuntimeError("service/tokenizer mismatch")
            for s,(item,_) in zip(samples,tasks,strict=True):
                s["turns"]=1 if isinstance(item[2],str) else len(item[2])
            batches.append(dict(family=family,rep=rep,**batch))
            print(name,family,rep,batch["counts"]["steps"],sizes,
                  [s["tokens"] for s in samples],flush=True)
    raw=tmp.read_bytes()
    if not raw.splitlines()[-1].startswith(b"Z "):
        raise ValueError("missing profile trailer")
    data=dict(config=config,trial=trial,arm=arm,gpu=gpu,bursts=batches,
              steps_sha256=hashlib.sha256(raw).hexdigest())
    with (path/(name+".jsonl")).open("x",encoding="utf8",newline="\n") as f:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f)
    tmp.rename(path/(name+".steps"))


def run(path,pilot):
    path.mkdir(parents=True,exist_ok=False)
    config={k:v for k,v in fingerprint().items() if k!="seed"}
    config.update(CONFIG)
    with multiturn.TOKENIZER.open("rb") as f:
        config["tokenizer_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    blocks=multiturn.select(3*len(ORDERS))
    for trial,arm in ([(1,"shared64")] if pilot else PLAN):
        run_one(path,trial,arm,config,blocks)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--pilot",action="store_true",help="smoke test the shared-budget arm only")
    args=cli.parse_args()
    run(args.output,args.pilot)
