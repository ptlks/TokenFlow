"""Re-run the 8- and 24-request FCFS bursts, varying only active slots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from compare import instance, metrics
from dialogue import DIGEST, SEED, LIMIT, burst, select
from serving import device

# Use the same eight-sequence context even when the scheduler gates to two slots.
# Reverse both factors in the second pass. Input order never changes.
PLAN = [(t,n) for t,order in [(1,(4,8,2)),(2,(2,8,4))] for n in order]


def settings():
    result = dict(data_sha256=DIGEST,seed=SEED,limit=LIMIT,budget=8192,engine_slots=8,
                  max_batch_tokens=512,backend="b13689",policy="fcfs")
    for path in (Path("build/tokenflow"),Path(".local/qwen.gguf")):
        with path.open("rb") as f:
            result[path.name]=hashlib.file_digest(f,"sha256").hexdigest()
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    warm,rows = select(Path(".local/oasst.gz"))
    cfg = settings()
    for trial,slots in PLAN:
        tag=f"{trial}-{slots}"
        stream=out/(tag+".steps.part")
        bursts=[]
        with instance("fcfs",profile=stream,slots=slots,engine_slots=8), ThreadPoolExecutor(24) as pool:
            start=metrics()
            if (start["slots"],start["engine_slots"],start["max_batch_tokens"],start["profiling"],
                start["kv_budget"],start["policy"],start["admission"])!=(slots,8,512,True,8192,"fcfs","off"):
                raise ValueError("profile not enabled or stale server")
            for i in range(0,len(warm),8):
                b=burst(pool,warm[i:i+8],i,LIMIT)
                if b["counts"]["completed"]!=8 or not all(r.get("ok") for r in b["samples"]):
                    raise ValueError("warm-up failed")
            gpu=device()
            print(tag,gpu,flush=True)
            for width in ((8,24) if trial==1 else (24,8)):
                for offset in range(0,len(rows),width):
                    b=burst(pool,rows[offset:offset+width],offset,LIMIT)
                    if b["counts"]["completed"]!=width or not all(r.get("ok") for r in b["samples"]):
                        raise ValueError("incomplete stream")
                    bursts.append(dict(policy="fcfs",width=width,limit=LIMIT,offset=offset,**b))
                print(tag,width,"elapsed ms",round(sum(b["duration_ms"] for b in bursts if b["width"]==width)),flush=True)
        data = stream.read_bytes()
        if not data.startswith(b"P1 ") or not data.splitlines()[-1].startswith(b"Z "):
            raise ValueError("truncated step profile")
        record = dict(config=cfg,trial=trial,slots=slots,gpu=gpu,bursts=bursts,
                      steps_sha256=hashlib.sha256(data).hexdigest())
        with (out/(tag+".jsonl")).open("x",encoding="utf8",newline="\n") as f:
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)
        stream.rename(out/(tag+".steps"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
