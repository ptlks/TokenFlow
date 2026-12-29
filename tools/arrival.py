"""Open-loop HTTP arrivals. Keep sending on schedule even if earlier calls are waiting."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from compare import instance, metrics
from dialogue import burst, request, select
from mixed import CONFIG, SEED, WIDTH, budgets
from serving import device

RATES = (1.5, 2.75, 6.0)
N = 3 * WIDTH
ORDER = [(rate, policy) for i, rate in enumerate(RATES)
         for policy in (("fcfs", "adaptive") if i%2==0 else ("adaptive", "fcfs"))]


def schedule(pool, rows, caps, rate):
    before = metrics()
    if before["outstanding"]:
        raise RuntimeError("measurement must start with an empty queue")
    start = time.monotonic() + .25
    jobs = [pool.submit(request, row, i, start+i/rate, cap)
            for i, (row, cap) in enumerate(zip(rows, caps, strict=True))]
    series = []
    while True:
        s = metrics()
        now = time.monotonic()
        if now >= start:
            series.append({"at_ms": round((now-start)*1000, 3),
                           **{k:s[k] for k in ("queued", "active", "positions", "reserved")},
                           **{k:s[k]-before[k] for k in ("tokens", "completed", "rejected")}})
        if all(j.done() for j in jobs) and not s["outstanding"]:
            break
        if now-start > 180:
            raise TimeoutError("arrival test did not drain")
        time.sleep(.2)
    samples = [j.result() for j in jobs]
    for sample, cap in zip(samples, caps, strict=True):
        sample["limit"] = cap
    counters = ("tokens","completed","cancelled","rejected","reorders","bypasses",
                "queue_full","queue_predicted","queue_expired")
    return dict(samples=samples, series=series,
                counts={key:s[key]-before[key] for key in counters if key in s})


def run(path):
    if path.exists() or path.with_suffix(".jsonl.part").exists():
        raise FileExistsError("choose a new JSONL output path")
    warm, rows = select(Path(".local/oasst.gz"), holdout_seed=SEED)
    random.Random(SEED+2).shuffle(warm)
    warm_caps, *groups = budgets()
    caps = [cap for group in groups for cap in group][:N]
    config = dict(CONFIG)
    del config["gap_ms"]
    for file in ("build/tokenflow", ".local/qwen.gguf"):
        with open(file,"rb") as f:
            config[Path(file).name] = hashlib.file_digest(f, "sha256").hexdigest()
    tmp = path.with_suffix(".jsonl.part")
    with tmp.open("x") as out:
        for rate, policy in ORDER:
            with instance(policy), ThreadPoolExecutor(N) as pool:
                if metrics()["policy"] != policy:
                    raise RuntimeError("wrong server")
                b = burst(pool, warm, 0, warm_caps, 5)
                if b["counts"]["completed"] != WIDTH or not all(s.get("ok") for s in b["samples"]):
                    raise RuntimeError("failed warm-up")
                gpu = device()
                result = schedule(pool, rows[:N], caps, rate)
                item = dict(config=config, gpu=gpu, policy=policy, rate=rate, **result)
                print(json.dumps(item, allow_nan=False, separators=(",",":")), file=out, flush=True)
                print(policy, rate, result["counts"], flush=True)
                if result["counts"]["cancelled"] or any(
                    not s.get("ok") and s.get("status") != 429 for s in result["samples"]
                ):
                    raise RuntimeError(f"unexpected request failure, see {tmp}")
    tmp.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
