"""Compare queue expiration and predictive admission under scheduled HTTP arrivals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from arrival import N, schedule
from compare import instance, metrics
from dialogue import burst, select
from mixed import CONFIG, SEED, WIDTH, budgets
from serving import device

MODES = ("off", "expire", "predict")
RATES = (2.75, 6.0)
TARGET = 2000
TRIALS = ((MODES,RATES), (MODES[::-1],RATES[::-1]))
AUDIT_TRIALS = ((("shadow",),RATES), (("shadow",),RATES[::-1]))
ORDER = [(trial,mode,rate) for trial,(modes,rates) in enumerate(TRIALS,1)
         for mode in modes for rate in rates]


def fingerprint():
    cfg = {k:v for k,v in CONFIG.items() if k!="gap_ms"}
    for file in ("build/tokenflow", ".local/qwen.gguf"):
        with open(file,"rb") as f:
            cfg[Path(file).name] = hashlib.file_digest(f, "sha256").hexdigest()
    return cfg


def run(path, *, shadow=False):
    path.mkdir(exist_ok=False, parents=True)
    warm, rows = select(Path(".local/oasst.gz"), holdout_seed=SEED)
    random.Random(SEED+2).shuffle(warm)
    warm_caps, *groups = budgets()
    caps = [cap for group in groups for cap in group][:N]
    cfg = fingerprint()
    for trial,(modes,rates) in enumerate(AUDIT_TRIALS if shadow else TRIALS,1):
        for mode in modes:
            limit = 0 if mode=="off" else TARGET
            target = path/f"{trial}-{mode}.jsonl"
            tmp = target.with_suffix(".jsonl.part")
            with instance("adaptive", max_queue_ms=limit, admission=mode), ThreadPoolExecutor(N) as pool:
                initial = metrics()
                if (initial["policy"],initial["admission"],initial["max_queue_ms"],
                        initial["slots"],initial["kv_budget"]) != ("adaptive",mode,limit,4,8192):
                    raise RuntimeError("wrong server configuration")
                # No queueing in warm-up. Each mode gets the same completed history.
                for i in range(0,WIDTH,4):
                    b = burst(pool, warm[i:i+4], i, warm_caps[i:i+4], 5)
                    if b["counts"]["completed"]!=4 or not all(s.get("ok") for s in b["samples"]):
                        raise RuntimeError("warm-up failed")
                with tmp.open("x", encoding="utf8", newline="\n") as out:
                    for rate in rates:
                        gpu = device()
                        b = schedule(pool, rows[:N], caps, rate)
                        item = dict(config=cfg, trial=trial, mode=mode, max_queue_ms=limit,
                                    rate=rate, gpu=gpu, policy="adaptive", **b)
                        print(json.dumps(item,allow_nan=False,separators=(",",":")),file=out,flush=True)
                        print(trial,mode,rate,b["counts"],flush=True)
                        if (b["counts"]["cancelled"] or any(not r.get("ok") and r.get("status")!=429
                                                           for r in b["samples"])):
                            raise RuntimeError(f"unexpected HTTP failure in {tmp}")
            tmp.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--shadow",action="store_true",help="log predictions but reject only at queue expiration")
    args = parser.parse_args()
    run(args.output,shadow=args.shadow)
