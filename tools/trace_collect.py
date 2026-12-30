"""Record non-text scheduling decisions on a matched, previously measured workload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
from pathlib import Path

from admission import TARGET, fingerprint
from arrival import schedule
from compare import instance, metrics
from dialogue import burst,read_groups,split
from mixed import SEED,LIMITS
from scenarios import HOLDOUT, RATE, SIZE, WIDTH, budgets, digest, workload
from scenario_report import WORKLOAD
from serving import device

BUDGETS = (8192,640)
ORDER = [(t,k) for t,bud in enumerate((BUDGETS,BUDGETS[::-1]),1) for k in bud]
TURN_SEED = 20261230
POLICIES = ("adaptive","adaptive-one","adaptive-turn")
TURN_ORDER = [(t,p) for t,order in enumerate((POLICIES,POLICIES[::-1]),1) for p in order]
REPEAT_SEED = 20261231
PAIR = ("adaptive","adaptive-turn")
REPEAT_ORDER = [(t,p) for t in range(1,5) for p in (PAIR if t%2 else PAIR[::-1])]


def turn_workload(path, *, repeats=False):
    warm,previous = workload(path)
    groups = read_groups(path)
    excluded = {item[0] for item,_ in previous}
    for seed in (None,SEED):
        train,test = split(groups,holdout_seed=seed)
        excluded.update(item[0] for item in train+test)
    pool = [r for r in groups["en"] if r[0] not in excluded and len(r[2].encode())<=320]
    rng = random.Random(TURN_SEED)
    items = rng.sample(pool,SIZE)
    if repeats:
        excluded.update(r[0] for r in items)
        rng = random.Random(REPEAT_SEED)
        fresh = rng.sample([r for r in pool if r[0] not in excluded],4*SIZE)
        batches = []
        for start in range(0,len(fresh),SIZE):
            caps = list(LIMITS)*(SIZE//len(LIMITS))
            rng.shuffle(caps)
            batches.append(list(zip(fresh[start:start+SIZE],caps,strict=True)))
        return warm,batches
    caps = list(LIMITS)*(SIZE//len(LIMITS))
    rng.shuffle(caps)
    return warm,list(zip(items,caps,strict=True))


def run(path, *, turns=False, repeats=False):
    source = Path(".local/oasst.gz")
    if repeats:
        warm,groups = turn_workload(source,repeats=True)
    else:
        warm,pairs = (turn_workload if turns else workload)(source)
        groups = [pairs,pairs[::-1]]
    if not turns and not repeats and signature(groups[0])!=WORKLOAD:
        raise ValueError("unexpected test questions")
    plan = []
    for trial,variant in (REPEAT_ORDER if repeats else TURN_ORDER if turns else ORDER):
        policy,budget = (variant,640) if turns or repeats else ("adaptive",variant)
        plan.append((trial,variant,policy,budget))
    seed = REPEAT_SEED if repeats else TURN_SEED if turns else HOLDOUT
    collect(path,warm,groups,plan,seed,reverse=not repeats)


def signature(batch):
    return digest([(item[0],item[1],cap) for item,cap in batch])


def collect(path,warm,groups,plan,seed,*,reverse=False):
    """Start a fresh process per measurement. All variants share the same warm-up."""
    path.mkdir(parents=True,exist_ok=False)
    caps = next(budgets())
    signatures = list(map(signature,groups))
    metadata = fingerprint()
    for trial,variant,policy,budget in plan:
        tag = f"{trial}-{variant}"
        trace = path/(tag+".trace.part")
        rows,limits = zip(*groups[trial-1],strict=True)
        with instance(policy,budget,max_queue_ms=TARGET,admission="shadow",trace=trace), \
                ThreadPoolExecutor(SIZE) as pool:
            s = metrics()
            if (s["policy"],s["admission"],s["max_queue_ms"],s["kv_budget"],s["slots"])!=(
                    policy,"shadow",TARGET,budget,4):
                raise RuntimeError("unexpected configuration")
            # The same warm-up pairs fit both budgets without queueing for KV.
            for i in range(0,WIDTH,2):
                b = burst(pool,warm[i:i+2],i,caps[i:i+2],5)
                if b["counts"]["completed"]!=2 or not all(r.get("ok") for r in b["samples"]):
                    raise RuntimeError("warm-up failed")
            gpu = device()
            b = schedule(pool,rows,limits,RATE)
            c = b["counts"]
            print(tag,gpu,c,flush=True)
            if (c["cancelled"] or c["rejected"]!=c["queue_expired"] or
                    any("trace_id" not in r or "error" in r for r in b["samples"])):
                raise RuntimeError(f"incomplete observation in {tag}")
        data = trace.read_bytes()
        lines = data.splitlines()
        if not lines[0].startswith((b"TF1 ",b"TF2 ",b"TF3 ")) or not lines[-1].startswith(b"Z "):
            raise ValueError("truncated trace or output not isolated")
        cfg = dict(metadata,budget=budget,scenario_seed=seed,
                   workload=signatures[0 if reverse else trial-1],
                   warm_width=2,trace_sha256=hashlib.sha256(data).hexdigest())
        entry = dict(config=cfg,trial=trial,mode="shadow",max_queue_ms=TARGET,rate=RATE,
                     policy=policy,gpu=gpu,**b)
        with (path/(tag+".jsonl")).open("x",encoding="utf8",newline="\n") as out:
            print(json.dumps(entry,allow_nan=False,separators=(",",":")),file=out)
        trace.rename(path/(tag+".trace"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--turns",action="store_true",help="compare skip protection on new questions")
    mode.add_argument("--repeats",action="store_true",help="four disjoint workloads with paired policies")
    args = cli.parse_args()
    run(args.output,turns=args.turns,repeats=args.repeats)
