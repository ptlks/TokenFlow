"""Matched KV budget and peak-reservation trials on disjoint OASST1 questions."""
import argparse
from pathlib import Path
import random

from dialogue import read_groups, split
from mixed import LIMITS, SEED
from scenarios import workload, SIZE
from trace_collect import collect, signature, turn_workload

SWEEP_SEED = 270101
BUDGETS = (640, 1024, 8192)
SWEEP = [(i+1, b, "adaptive-turn", b) for i in range(3) for b in BUDGETS[i:]+BUDGETS[:i]]
PEAK_SEED = 270102
PAIR = ("adaptive-turn", "adaptive-peak")
PEAK = [(i, p, p, 640) for i in range(1, 5) for p in (PAIR if i%2 else PAIR[::-1])]


def questions(path, *, peak=False):
    groups = read_groups(path)
    warm, scenario = workload(path)
    _, first = turn_workload(path)
    _, repeats = turn_workload(path, repeats=True)
    old = {item[0] for batch in [scenario,first,*repeats] for item,_ in batch}
    for seed in (None,SEED):
        for group in split(groups,holdout_seed=seed):
            old.update(r[0] for r in group)
    pool = [r for r in groups["en"] if r[0] not in old and len(r[2].encode())<=320]
    rng = random.Random(SWEEP_SEED)
    fresh = rng.sample(pool,3*SIZE)
    if peak:
        old.update(r[0] for r in fresh)
        rng = random.Random(PEAK_SEED)
        fresh = rng.sample([r for r in pool if r[0] not in old],4*SIZE)
    batches = []
    for start in range(0,len(fresh),SIZE):
        caps = list(LIMITS)*(SIZE//len(LIMITS))
        rng.shuffle(caps)
        batches.append(list(zip(fresh[start:start+SIZE],caps,strict=True)))
    return warm,batches


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--peak",action="store_true",help="compare two reservation rules at 640")
    args = cli.parse_args()
    warm,batches = questions(Path(".local/oasst.gz"),peak=args.peak)
    print("Workload signatures",*map(signature,batches),sep="\n",flush=True)
    collect(args.output,warm,batches,PEAK if args.peak else SWEEP,PEAK_SEED if args.peak else SWEEP_SEED)
