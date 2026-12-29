"""Run the same staggered dialogue bursts with a smaller admission budget."""
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare import instance, metrics
from dialogue import burst, select, LIMIT

POLICIES = ["fcfs", "fit", "guarded", "cooldown"]
BUDGET, WIDTH, GAP_MS = 320, 24, 5


def measure(policy, run, warm, test, output):
    with instance(policy, BUDGET), ThreadPoolExecutor(WIDTH) as pool:
        if metrics()["kv_budget"] != BUDGET:
            raise RuntimeError("unexpected server budget")
        for group in (warm, test):
            for offset in range(0, len(group), WIDTH):
                items = group[offset:offset+WIDTH]
                row = burst(pool, items, offset, LIMIT, GAP_MS)
                counts = row["counts"]
                if (counts["completed"] != len(items) or counts["rejected"] or counts["cancelled"]
                        or not all(s.get("ok") for s in row["samples"])
                        or counts["tokens"] != sum(s["tokens"] for s in row["samples"])):
                    raise RuntimeError(row)
                if group is test:
                    row.update(policy=policy, run=run, budget=BUDGET, limit=LIMIT,
                               gap_ms=GAP_MS, offset=offset)
                    print(json.dumps(row), file=output, flush=True)
                    print(run, policy, offset, counts["bypasses"], counts["blocked"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bounded", action="store_true", help="run the two extra skip-cap trials")
    args = parser.parse_args()
    warm, test = select(Path(".local/oasst.gz"))
    path = "build/bounded.jsonl" if args.bounded else "build/budget.jsonl"
    policies = ["bounded"] if args.bounded else POLICIES
    with Path(path).open("w") as output:
        for run, order in enumerate((policies, policies[::-1]), 1):
            for policy in order:
                measure(policy, run, warm, test, output)
