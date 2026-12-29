"""Validate and summarize a complete paired experiment without loading a model."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from mixed import BATCHES, CONFIG, GAP, LIMITS, ORDERS, POLICIES, WIDTH, budgets

MODEL_SHA = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
ORDINAL = [(trial, policy) for trial, order in enumerate(ORDERS, 1) for policy in order]


def sampled(row):
    return row["tokens"] + (row["finish"] == "stop")


def check_sample(s, index, cap, policy, reference):
    if s["index"] != index or s["limit"] != cap or not s["ok"] or s["status"] != 200:
        raise ValueError(f"failed or misplaced request {index}")
    signature = s["id"], s["lang"], s["prompt"], cap
    if reference.setdefault(index, signature) != signature:
        raise ValueError(f"mismatched prompt or limit at {index}")
    if not (1 <= s["prompt"] <= 4096 - cap and 1 <= s["tokens"] <= sampled(s) <= cap):
        raise ValueError("invalid token counts")
    if s["finish"] not in ("length", "stop") or (s["finish"] == "length" and s["tokens"] != cap):
        raise ValueError("invalid finish reason")
    for key in ("lag_ms", "ttft_ms", "e2e_ms", "wait_ms", "service_ms", "estimate_ms",
                "cap_ms", "median_ms", "mean_ms", "upper_ms"):
        if not math.isfinite(s[key]) or s[key] < 0:
            raise ValueError(f"invalid {key}")
    if s["ttft_ms"] > s["e2e_ms"] or s["e2e_ms"] <= 0:
        raise ValueError("invalid response timing")
    if s["tokens"] > 1 and not (0 < s["tpot_ms"] <= s["service_ms"]):
        raise ValueError("invalid time per token")
    if not 0 <= s["support"] <= min(256, index // WIDTH * WIDTH + WIDTH - 1):
        raise ValueError("invalid support")
    if not 1 <= s["predicted_steps"] <= cap or (s["support"] < 8 and s["predicted_steps"] != cap):
        raise ValueError("invalid arrival estimate")
    if (sampled(s) > 32) != ("remaining32" in s):
        raise ValueError("unexpected or missing conditional forecast")
    if sampled(s) > 32 and not 1 <= s["remaining32"] <= cap - 32:
        raise ValueError("invalid conditional forecast")
    bound = 0 if policy == "fcfs" else 4 if policy.startswith("adaptive") else WIDTH - 1
    if not 0 <= s["skips"] <= bound:
        raise ValueError(f"skip limit exceeded by {policy}")


def validate(records):
    expected = [(trial, policy, batch, caps) for trial, policy in ORDINAL
                for batch, caps in enumerate(budgets())]
    if len(records) != len(expected):
        raise ValueError("expected all policies, repeats and warm-up bursts")
    reference = {}
    config = records[0]["config"]
    if (any(config.get(k) != v for k, v in CONFIG.items()) or config["qwen.gguf"] != MODEL_SHA
            or len(config["tokenflow"]) != 64):
        raise ValueError("wrong model or benchmark configuration")
    devices = set()
    for b, (trial, policy, batch, caps) in zip(records, expected):
        if (b["trial"], b["policy"], b["batch"]) != (trial, policy, batch) or b["config"] != config:
            raise ValueError("wrong order, different configuration or changed binary")
        if b["gpu"]:
            devices.add((b["gpu"]["name"], b["gpu"]["driver_version"]))
        rows, counts = b["samples"], b["counts"]
        if (len(rows) != WIDTH or counts["completed"] != WIDTH or counts["rejected"]
                or counts["cancelled"] or counts["tokens"] != sum(s["tokens"] for s in rows)):
            raise ValueError("incomplete burst or inconsistent counters")
        if not 0 <= counts["bypasses"] <= counts["reorders"] <= sum(s["skips"] for s in rows):
            raise ValueError("invalid reorder counters")
        for i, (s, cap) in enumerate(zip(rows, caps)):
            check_sample(s, batch * WIDTH + i, cap, policy, reference)
        sent = [i * GAP + s["lag_ms"] for i, s in enumerate(rows)]
        elapsed = max(t + s["e2e_ms"] for t, s in zip(sent, rows)) - min(sent)
        if not math.isclose(elapsed, b["duration_ms"], abs_tol=1e-5):
            raise ValueError("inconsistent burst duration")
    if len(devices) > 1:
        raise ValueError("device or driver changed")
    if len({x[0] for x in reference.values()}) != BATCHES * WIDTH:
        raise ValueError("duplicate prompt in warm-up / evaluation")
    for start, end in ((0, WIDTH), (WIDTH, BATCHES * WIDTH)):
        langs = Counter(reference[i][1] for i in range(start, end))
        if langs != {"zh": (end - start)//2, "en": (end - start)//2}:
            raise ValueError("language split changed")


def load(path):
    files = ([path / f"{trial}-{policy}.jsonl" for trial, policy in ORDINAL]
             if path.is_dir() else [path])
    records = [json.loads(line) for file in files for line in file.read_text(encoding="utf8").splitlines()]
    validate(records)
    return records


def quantile(xs, p):
    # Linear interpolation at (n-1)*p.
    xs = sorted(xs)
    at = (len(xs)-1)*p
    lo = int(at)
    return xs[lo] + (at-lo)*(xs[math.ceil(at)]-xs[lo])


def summarize(bursts):
    rows = [s for b in bursts for s in b["samples"]]
    def values(key):
        return [s[key] for s in rows if key in s]
    elapsed = sum(b["duration_ms"] for b in bursts) / 1000
    out = dict(n=len(rows), mean_ms=mean(values("e2e_ms")),
               ttft_mean_ms=mean(values("ttft_ms")), wait_mean_ms=mean(values("wait_ms")),
               wait_max_ms=max(values("wait_ms")), tpot_ms=mean(values("tpot_ms")),
               tpot_n=len(values("tpot_ms")), rps=len(rows)/elapsed,
               sampled_per_s=sum(map(sampled,rows))/elapsed, visible_per_s=sum(values("tokens"))/elapsed,
               stop=sum(s["finish"] == "stop" for s in rows), max_skips=max(values("skips")),
               passed=sum(n>0 for n in values("skips")), reorders=sum(b["counts"]["reorders"] for b in bursts),
               backfills=sum(b["counts"]["bypasses"] for b in bursts), lag_max_ms=max(values("lag_ms")))
    for metric in ("ttft", "e2e"):
        for p in (50, 95, 99):
            out[f"{metric}_p{p}_ms"] = quantile(values(metric+"_ms"), p/100)
    for limit in LIMITS:
        group = [s for s in rows if s["limit"] == limit]
        out[f"wait_{limit}_ms"] = mean(s["wait_ms"] for s in group)
        out[f"mean_{limit}_ms"] = mean(s["e2e_ms"] for s in group)
    return out


def errors(rows):
    longer = [s for s in rows if sampled(s)>32]
    for unit, key, data, actual in [
        ("steps", "limit", rows, sampled), ("steps", "predicted_steps", rows, sampled),
        ("ms", "cap_ms", rows, lambda s:s["service_ms"]),
        ("ms", "median_ms", rows, lambda s:s["service_ms"]),
        ("ms", "mean_ms", rows, lambda s:s["service_ms"]),
        ("after32", "cap32", longer, lambda s:sampled(s)-32),
        ("after32", "remaining32", longer, lambda s:sampled(s)-32),
    ]:
        if not data:
            continue
        diff = [(s["limit"]-32 if key=="cap32" else s[key]) - actual(s) for s in data]
        yield dict(unit=unit, predictor=key, n=len(diff), mae=mean(map(abs,diff)),
                   rmse=math.sqrt(mean(d*d for d in diff)), bias=mean(diff))


def tables(records):
    perf, forecasts = [], []
    for trial in [1, 2, "all"]:
        for policy in POLICIES:
            group = [b for b in records if b["batch"] > 0 and b["policy"] == policy
                     and trial in (b["trial"], "all")]
            perf.append(dict(trial=trial, policy=policy, **summarize(group)))
            if policy == "fcfs":
                rows = [s for b in group for s in b["samples"]]
                forecasts.extend(dict(trial=trial, **e) for e in errors(rows))
    return perf, forecasts


def rounded(row):
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def write_csv(file, rows):
    with file.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(rounded, rows))


def dashboard(records, perf, forecasts):
    # Keep only numerical results in the offline page, no prompt IDs.
    series = {p: [] for p in POLICIES}
    keys = ("limit", "tokens", "skips", "ttft_ms", "e2e_ms", "wait_ms", "service_ms",
            "predicted_steps", "prompt")
    for b in records:
        if b["batch"]:
            series[b["policy"]].extend(rounded({k: s[k] for k in keys}) for s in b["samples"])
    data = {"summary": list(map(rounded, perf)), "series": series,
            "forecasts": [rounded(e) for e in forecasts if e["trial"] == "all"]}
    template = Path(__file__).with_name("mixed.html").read_text(encoding="utf8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*DATA*/", payload)


def report(records, out):
    perf, forecasts = tables(records)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "summary.csv", perf)
    write_csv(out / "predictions.csv", forecasts)
    (out / "index.html").write_text(dashboard(records, perf, forecasts), encoding="utf8", newline="\n")
    for row in perf:
        if row["trial"] == "all":
            print(row["policy"], "mean %.1f ms, P95 TTFT %.1f ms, %.3f req/s" %
                  (row["mean_ms"], row["ttft_p95_ms"], row["rps"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="raw run directory or merged JSONL")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load(args.source)
    report(data, args.output)
    if args.source.is_dir():
        with (args.output/"mixed.jsonl").open("w", encoding="utf8", newline="\n") as out:
            for record in data:
                print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=out)
