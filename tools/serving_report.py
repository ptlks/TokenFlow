"""Verify final results and regenerate the offline, same-client report."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from serving import CONFIG, GAP_MS, LIMIT, ORDERS


def load(path):
    groups = {}
    expected = [(run, name, width, start)
                for run, order in enumerate(ORDERS, 1)
                for name in order
                for width in ((8, 24) if run == 1 else (24, 8))
                for start in range(0, 120, width)]
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if len(rows) != len(expected):
        raise ValueError("partial or duplicated trial")
    reference = {}
    for row, key in zip(rows, expected):
        run, name, width, start = key
        if tuple(row[k] for k in ("run","engine","width","offset")) != key:
            raise ValueError(f"unexpected trial order at {key}")
        samples = row["samples"]
        if len(samples) != width or row["config"] != CONFIG:
            raise ValueError(f"inconsistent configuration or width at {key}")
        if row.get("before") and row.get("loaded"):
            for attr in ("name", "driver_version"):
                if row["before"][attr] != row["loaded"][attr]:
                    raise ValueError(f"device changed in {key}")
        for index, s in enumerate(samples, start):
            sig = (s["id"], s["lang"], s["prompt"])
            if reference.setdefault(index, sig) != sig:
                raise ValueError(f"prompt ID, language or length changed at {index}")
            if not (0 < s["prompt"] <= 4096 - LIMIT and 0 < s["sampled"] <= LIMIT
                    and s["finish"] in ("stop", "length")
                    and (s["finish"] != "length" or s["sampled"] == LIMIT)
                    and 0 < s["ttft_ms"] <= s["e2e_ms"] < math.inf
                    and 0 <= s["lag_ms"] < math.inf):
                raise ValueError(f"invalid measurement at {key} #{index}")
        groups.setdefault((run, name, width), []).append(samples)
    if len(set(s[0] for s in reference.values())) != 120:
        raise ValueError("duplicate prompts")
    return groups


def duration(batch):
    starts = [s["lag_ms"]+i*GAP_MS for i, s in enumerate(batch)]
    return max(t+s["e2e_ms"] for t,s in zip(starts,batch))-min(starts)


def summary(run, name, width, batches):
    samples = [s for b in batches for s in b]
    def quantile(key, p):
        return round(sorted(s[key] for s in samples)[math.ceil(p*len(samples)/100)-1], 2)
    seconds = sum(map(duration, batches))/1000
    sampled = sum(s["sampled"] for s in samples)
    return dict(run=run, engine=name, width=width, n=len(samples), sampled=sampled,
                capped=sum(s["finish"] == "length" for s in samples),
                seconds=round(seconds, 3), req_s=round(len(samples)/seconds, 3),
                sampled_s=round(sampled/seconds, 2), ttft_p50_ms=quantile("ttft_ms", 50),
                ttft_p95_ms=quantile("ttft_ms", 95), ttft_p99_ms=quantile("ttft_ms", 99),
                e2e_mean_ms=round(mean(s["e2e_ms"] for s in samples), 2),
                e2e_p95_ms=quantile("e2e_ms", 95), e2e_p99_ms=quantile("e2e_ms",99),
                lag_max_ms=quantile("lag_ms",100))


def render(directory):
    groups = load(directory / "serving.jsonl")
    stats = []
    for run in (0, 1, 2):
        for width in (8, 24):
            for name in ORDERS[0]:
                trials = (1, 2) if run == 0 else (run,)
                batches = [b for k in trials for b in groups[k, name, width]]
                stats.append(summary(run, name, width, batches))
    with (directory / "summary.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=stats[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    # Keep the page independent of the data files and omit prompt IDs.
    points = {f"{k}-{name}-{width}":
              [[round(s["ttft_ms"]), round(s["e2e_ms"]), s["prompt"], s["sampled"]]
               for b in batches for s in b] for (k,name,width),batches in groups.items()}
    page = Path(__file__).with_name("serving.html").read_text(encoding="utf8")
    html = page.replace("__SUMMARY__",json.dumps(stats)).replace("__POINTS__",json.dumps(points))
    (directory / "index.html").write_text(html, encoding="utf8")
    return stats


if __name__ == "__main__":
    for row in render(Path(sys.argv[1]))[:4]:
        print(row["engine"], row["width"], row["sampled_s"], row["ttft_p95_ms"], row["e2e_p95_ms"])
