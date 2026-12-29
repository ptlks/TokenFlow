"""Validate matched runs, write a CSV and an offline, per-request comparison."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from budget import BUDGET, WIDTH, GAP_MS, LIMIT, POLICIES


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p/100)-1]


def load(folder):
    groups = {(run, policy): [] for run in (1, 2) for policy in [*POLICIES, "bounded"]}
    for file in ("budget.jsonl", "bounded.jsonl"):
        for line in (folder / file).read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            groups[row["run"], row["policy"]].append(row)
    reference = None
    for key, rows in groups.items():
        if [r["offset"] for r in rows] != list(range(0, 120, WIDTH)):
            raise ValueError(f"missing or reordered batches: {key}")
        signature = []
        for r in rows:
            samples, counts = r["samples"], r["counts"]
            if (r["budget"], r["gap_ms"], r["limit"]) != (BUDGET, GAP_MS, LIMIT):
                raise ValueError("inconsistent settings")
            if (len(samples) != WIDTH or counts["completed"] != WIDTH or counts["rejected"]
                    or counts["cancelled"] or r["duration_ms"] <= 0
                    or counts["tokens"] != sum(s["tokens"] for s in samples)):
                raise ValueError(f"invalid counters: {key}")
            for i, s in enumerate(samples, r["offset"]):
                if not s["ok"] or s["index"] != i or s["status"] != 200:
                    raise ValueError(f"invalid request: {key} #{i}")
                if key[1] in ("guarded", "cooldown", "bounded") and s["skips"] > 4:
                    raise ValueError(f"skip cap exceeded: {key} #{i}")
                signature.append((s["id"], s["prompt"]))
        if len({uid for uid, _ in signature}) != 120:
            raise ValueError("duplicate prompt")
        if reference is not None and reference != signature:
            raise ValueError(f"unmatched questions: {key}")
        reference = signature
    return groups


def summarize(run, policy, rows):
    samples = [s for r in rows for s in r["samples"]]
    def total(name):
        return sum(r["counts"][name] for r in rows)
    def values(name):
        return [s[name] for s in samples if name in s]
    return dict(run=run, policy=policy, n=len(samples),
                mean_e2e_ms=round(mean(values("e2e_ms")), 1),
                p95_e2e_ms=round(percentile(values("e2e_ms"), 95), 1),
                p99_e2e_ms=round(percentile(values("e2e_ms"), 99), 1),
                p95_ttft_ms=round(percentile(values("ttft_ms"), 95), 1),
                p99_ttft_ms=round(percentile(values("ttft_ms"), 99), 1),
                mean_tpot_ms=round(mean(values("tpot_ms")), 2),
                max_wait_ms=round(max(values("wait_ms")), 1),
                tokens=total("tokens"),
                tokens_s=round(1000*total("tokens")/sum(r["duration_ms"] for r in rows), 1),
                opportunities=total("opportunities"), bypasses=total("bypasses"),
                blocked=total("blocked"), max_skips=max(values("skips")),
                capped=sum(s["finish"] == "length" for s in samples))


def render(folder):
    groups = load(folder)
    summary, points = [], {}
    for run in (0, 1, 2):
        for policy in [*POLICIES, "bounded"]:
            rows = [r for (k, name), batch in groups.items()
                    if policy == name and run in (0, k) for r in batch]
            summary.append(summarize(run, policy, rows))
            if run:
                points[f"{run}-{policy}"] = [
                    [s["prompt"], s["tokens"], s["skips"], round(s["wait_ms"]),
                     round(s["ttft_ms"]), round(s["e2e_ms"])]
                    for r in rows for s in r["samples"]]
    with (folder / "budget.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.DictWriter(output, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    template = Path(__file__).with_name("budget.html").read_text(encoding="utf8")
    html = template.replace("__SUMMARY__", json.dumps(summary)).replace("__POINTS__", json.dumps(points))
    (folder / "budget.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build"))
