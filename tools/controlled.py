"""Hold FCFS service durations fixed to isolate reordering effects in C++ replay."""
import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import mean
import subprocess

from mixed import GAP, LIMITS, WIDTH
from mixed_report import load, quantile, write_csv

SKIPS = (0, 1, 2, 4, 8)
WAITS = (500, 1000, 2000, 4000, 8000)
FORECASTS = ("cap_ms", "mean_ms")


@dataclass(frozen=True)
class Case:
    policy: str
    forecast: str
    skip: int = 4
    wait: int = 2000


def cases():
    yield Case("fcfs", "cap_ms")
    yield Case("sjf", "median_ms")
    yield Case("hrrn", "median_ms")
    for forecast in FORECASTS:
        for skip in SKIPS:
            for wait in WAITS:
                # All zero-skip variants give FCFS. Keep one as an invariant.
                if skip or wait == 2000:
                    yield Case("adaptive", forecast, skip, wait)


def trace(rows, forecast):
    # Durations are used only in the last column. No fit/feedback policy
    # consumes early/late here, so leave both unknown.
    lines = ["# id arrival prompt max_new estimate early late actual_ticks"]
    for i, s in enumerate(rows):
        lines.append(f'{s["index"]-WIDTH+1} {i*GAP} {s["prompt"]} {s["limit"]} '
                     f'{s[forecast]:.9f} 0 0 {math.ceil(s["service_ms"])}')
    return "\n".join(lines) + "\n"


def run_one(program, file, burst, case):
    cmd = [program, file, "--policy", case.policy, "--skip-limit", str(case.skip),
           "--wait-limit", str(case.wait), "--detail"]
    output = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
    decisions = list(csv.DictReader(output.stdout.splitlines()))
    samples = {s["index"]-WIDTH+1:s for s in burst["samples"]}
    if len(decisions) != WIDTH or {int(d["id"]) for d in decisions} != set(samples):
        raise ValueError("missing or duplicate admissions")
    running = []
    for d in decisions:
        s = samples[int(d["id"])]
        start, end = int(d["start"]), int(d["finish"])
        running = [until for until in running if until > start]
        if (len(running) >= 4 or start < int(d["arrival"]) or d["reason"] == "backfill"
                or end - start != math.ceil(s["service_ms"])):
            raise ValueError("unexpected slot, KV or duration change")
        running.append(end)
        if case.policy == "adaptive" and int(d["skips"]) > case.skip:
            raise ValueError("skip bound violated")
        yield dict(trial=burst["trial"], batch=burst["batch"], id=int(d["id"]),
                   limit=s["limit"], start=start, finish=end, wait=int(d["wait"]),
                   elapsed=end-int(d["arrival"]), skips=int(d["skips"]))


def stats(rows):
    metrics = dict(n=len(rows), mean_ms=mean(r["elapsed"] for r in rows),
                   p95_ms=quantile([r["elapsed"] for r in rows], .95),
                   max_wait_ms=max(r["wait"] for r in rows),
                   max_skips=max(r["skips"] for r in rows),
                   reordered_pairs=sum(r["skips"] for r in rows))
    for limit in LIMITS:
        metrics[f"wait_{limit}_ms"] = mean(r["wait"] for r in rows if r["limit"] == limit)
    return metrics


def run(program, source, out):
    batches = [b for b in load(source) if b["policy"] == "fcfs" and b["batch"]]
    traces = out/"traces"
    traces.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, b in enumerate(batches):
        for key in (*FORECASTS, "median_ms"):
            path = traces / f'{b["trial"]}-{b["batch"]}-{key}.tsv'
            path.write_text(trace(b["samples"], key), encoding="utf8", newline="\n")
            files[i,key] = path
    summary, baseline = [], None
    for case in cases():
        rows = [r for i, b in enumerate(batches) for r in run_one(program, files[i,case.forecast], b, case)]
        if case.policy == "fcfs":
            baseline = rows
        if not case.skip and rows != baseline:
            raise ValueError("zero skips must reproduce FCFS exactly")
        for trial in (1,2,"all"):
            group = [r for r in rows if trial in ("all",r["trial"])]
            summary.append(dict(trial=trial, **vars(case), **stats(group)))
        if case.skip == 4 and case.wait == 2000:
            write_csv(out / f"{case.policy}-{case.forecast}.csv", rows)
            print(case.policy, case.forecast, "simulated mean %.1f ms, P95 %.1f ms" %
                  (summary[-1]["mean_ms"], summary[-1]["p95_ms"]))
    write_csv(out/"summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("build-cpu/replay"))
    parser.add_argument("--source", type=Path, default=Path("results/mixed/mixed.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("build/controlled"))
    args = parser.parse_args()
    run(args.replay.resolve(), args.source, args.out)
