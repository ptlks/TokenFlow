"""Fresh, paired GPU trials of point and sampled queue forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from admission import TARGET, fingerprint
from arrival import schedule
from compare import instance, metrics
from dialogue import burst, read_groups, split
from mixed import LIMITS, SEED, WIDTH, budgets
from serving import device

HOLDOUT = 20261229
RATE = 6.0
SIZE = 72
MODES = ("risk-shadow", "predict", "consensus")
ORDER = [(trial, mode) for trial, modes in enumerate((MODES, MODES[::-1]), 1) for mode in modes]
DRAWS, QUORUM = 32, 24


def digest(items):
    # Stable identity of the ordered (prompt ID, language, output cap) list.
    data = json.dumps(items, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()


def workload(path):
    groups = read_groups(path)
    original, dialogue = split(groups)
    warm, mixed = split(groups, holdout_seed=SEED)
    excluded = {r[0] for r in original + dialogue + warm + mixed}
    rng = random.Random(HOLDOUT)
    pairs = []
    for lang, n in (("zh", 18), ("en", 54)):
        pool = [r for r in groups[lang] if r[0] not in excluded and len(r[2].encode())<=1024]
        rows = rng.sample(pool, n)
        pairs.extend(zip(rows, list(LIMITS)*(n//len(LIMITS)), strict=True))
    rng.shuffle(pairs)
    random.Random(SEED+2).shuffle(warm)
    return warm, pairs


def run(path, *, repeat_shadow=False):
    path.mkdir(parents=True, exist_ok=False)
    warm, pairs = workload(Path(".local/oasst.gz"))
    signature = digest([(r[0],r[1],cap) for r,cap in pairs])
    cfg = dict(fingerprint(), scenario_seed=HOLDOUT, workload=signature,
               draws=DRAWS, quorum=QUORUM)
    print("Workload",signature,flush=True)
    caps = next(budgets())
    initial_mib = None
    for trial,mode in ([(2,"risk-shadow")] if repeat_shadow else ORDER):
        order = pairs if trial==1 else pairs[::-1]
        items,limits = zip(*order,strict=True)
        target = path/f"{trial}-{mode}.jsonl"
        tmp = target.with_suffix(".jsonl.part")
        with instance("adaptive",max_queue_ms=TARGET,admission=mode), ThreadPoolExecutor(SIZE) as pool:
            s = metrics()
            if (s["policy"],s["admission"],s["max_queue_ms"],s["kv_budget"],s["slots"])!=(
                    "adaptive",mode,TARGET,8192,4):
                raise RuntimeError("unexpected configuration")
            for i in range(0,WIDTH,4):
                b = burst(pool,warm[i:i+4],i,caps[i:i+4],5)
                if b["counts"]["completed"]!=4 or not all(r.get("ok") for r in b["samples"]):
                    raise RuntimeError("warm-up failed")
            gpu = device()
            if gpu and gpu["memory.used"].isdigit():
                memory = int(gpu["memory.used"])
                if initial_mib is None:
                    initial_mib = memory
                if abs(memory-initial_mib)>512:
                    print(f"Check device load: GPU memory changed from {initial_mib} to {memory} MiB.",
                          flush=True)
            b = schedule(pool,items,limits,RATE)
            entry = dict(config=cfg, trial=trial, mode=mode, max_queue_ms=TARGET,
                         rate=RATE, policy="adaptive", gpu=gpu, **b)
            with tmp.open("x", encoding="utf8", newline="\n") as out:
                print(json.dumps(entry,allow_nan=False,separators=(",",":")),file=out)
            print(trial,mode,b["counts"],flush=True)
            if b["counts"]["cancelled"] or any(not r.get("ok") and r.get("status")!=429
                                                for r in b["samples"]):
                raise RuntimeError(f"unexpected HTTP failure in {tmp}")
        tmp.rename(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--repeat-shadow",action="store_true",
                        help="repeat just the second risk-shadow trial in a separate directory")
    args = parser.parse_args()
    run(args.output,repeat_shadow=args.repeat_shadow)
