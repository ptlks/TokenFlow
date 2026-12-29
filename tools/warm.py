"""Paired burst experiment with online calibration and an output-length shift."""
import json
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from compare import instance, metrics, stream

SHORT = "Answer only with the number 42."
LONG = "Count from 1 to 200, one number per line."
LIMIT = 128


def burst(pool, repeats, instructions):
    before = metrics()
    start = time.monotonic() + .12
    jobs = [pool.submit(stream, index, count, start, prompt, LIMIT)
            for index, (count, prompt) in enumerate(zip(repeats, instructions, strict=True))]
    samples = [job.result() for job in jobs]
    for _ in range(100):
        after = metrics()
        if not after["outstanding"] and not after["reserved"]:
            break
        time.sleep(.01)
    if after["outstanding"] or after["reserved"] or after["completed"]-before["completed"] != len(samples):
        raise RuntimeError(after)
    if sum(sample["tokens"] for sample in samples) != after["tokens"]-before["tokens"]:
        raise RuntimeError("token accounting mismatch")
    return {"samples":samples, "margin_before":before["margin"], "margin_after":after["margin"],
            **{key:after[key]-before[key] for key in
               ("calibrated","opportunities","bypasses","blocked","steps","tokens")}}


PROFILES = {"base":[3900,1500,3300,900], "tight":[3900,1900,3750,680]}


def experiment(policy, profile):
    with instance(policy), ThreadPoolExecutor(4) as pool:
        for count in [300, 1060]:
            for _ in range(6):
                yield "warmup", burst(pool, [count]*4, [SHORT]*4)
        for phase in ["match","shift","shift","shift","shift","recovery"]:
            last = LONG if phase == "shift" else SHORT
            yield phase, burst(pool,PROFILES[profile],[LONG,SHORT,SHORT,last])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument("--policies", nargs="+", choices=["fixed","guarded","fcfs","fit","bounded","sjf","hrrn","cooldown","adaptive","adaptive-cap"],
                        default=["guarded","fixed","fcfs"])
    args = parser.parse_args()
    prefix = "warm" if args.profile=="base" else "tight"
    for name in args.policies:
        with Path("build",f"{prefix}-{name}.jsonl").open("w") as output:
            for number,(phase,result) in enumerate(experiment(name,args.profile)):
                row = {"policy":name,"phase":phase,"number":number,**result}
                print(json.dumps(row),file=output,flush=True)
                if phase != "warmup":
                    print(name,phase,result["calibrated"],result["bypasses"],result["blocked"],
                          round(result["margin_after"],3),flush=True)
