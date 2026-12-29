"""Run paired, mixed-output-budget experiments on previously unused OASST1 prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from compare import instance, metrics
from dialogue import burst, select, DIGEST
from serving import device

SEED = 20261228
LIMITS = (32, 96, 256)
WIDTH = 24
GAP = 5
POLICIES = ("fcfs", "sjf", "hrrn", "adaptive-cap", "adaptive")
ORDERS = (POLICIES, POLICIES[::-1])
BATCHES = 6  # first burst warms the server and seeds its history
CONFIG = {"seed": SEED, "data_sha256": DIGEST, "gap_ms": GAP, "slots": 4, "budget": 8192,
          "model": "Qwen2.5-3B-Instruct-Q4_K_M", "backend": "b13689"}


def budgets():
    rng = random.Random(SEED + 1)
    for _ in range(BATCHES):
        caps = list(LIMITS) * (WIDTH // len(LIMITS))
        rng.shuffle(caps)
        yield caps


def run(path, prompts):
    path.mkdir(exist_ok=True, parents=True)
    fingerprint = dict(CONFIG)
    for file in ("build/tokenflow", ".local/qwen.gguf"):
        with open(file, "rb") as f:
            fingerprint[Path(file).name] = hashlib.file_digest(f, "sha256").hexdigest()
    for trial, order in enumerate(ORDERS, 1):
        for policy in order:
            target = path / f"{trial}-{policy}.jsonl"
            if target.exists():
                raise FileExistsError(f"use an empty output directory, found {target}")
            tmp = target.with_suffix(".jsonl.part")
            with instance(policy), ThreadPoolExecutor(WIDTH) as pool, tmp.open("x") as output:
                if metrics()["kv_budget"] != CONFIG["budget"]:
                    raise RuntimeError("wrong KV budget")
                gpu = device()
                for batch, caps in enumerate(budgets()):
                    start = batch * WIDTH
                    result = burst(pool, prompts[start:start+WIDTH], start, caps, GAP)
                    for row, cap in zip(result["samples"], caps, strict=True):
                        row["limit"] = cap
                    item = dict(policy=policy, trial=trial, batch=batch, config=fingerprint, gpu=gpu, **result)
                    print(json.dumps(item, allow_nan=False, separators=(",", ":")), file=output, flush=True)
                    counts = result["counts"]
                    print(trial, policy, batch, counts["completed"], round(result["duration_ms"]),
                          "ms, reorders", counts["reorders"], flush=True)
                    if (counts["completed"] != WIDTH or counts["cancelled"] or counts["rejected"]
                            or not all(r.get("ok") for r in result["samples"])):
                        raise RuntimeError(f"incomplete burst, see {tmp}")
            tmp.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    warm, test = select(Path(".local/oasst.gz"), holdout_seed=SEED)
    random.Random(SEED + 2).shuffle(warm)
    run(args.output, warm + test)
