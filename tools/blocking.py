"""Classify each expired request by its last feasible scheduling round."""
import argparse
from collections import Counter
from pathlib import Path

from mixed_report import write_csv
from trace_report import read

CATEGORIES = ("no_round", "no_slot", "no_kv", "older", "newer", "idle")


def explain(log, expired):
    """Use exact event order. Only count checks before expiration, never later releases."""
    header, *events = log.splitlines()
    capacity, slots, _, _, deadline = map(int, header.split()[1:6])
    active, pending, sizes = set(), {}, {}
    stats = {uid: Counter() for uid in expired}
    last = {}
    for event in events:
        fields = event.split()
        if fields[0] == "A":
            uid = int(fields[1])
            sizes[uid] = int(fields[4]) + int(fields[5])
            if uid in expired:
                pending[uid] = float(fields[2])
        elif fields[0] == "F":
            active.remove(int(fields[1]))
        elif fields[0] == "T":
            now = float(fields[1])
            batch = list(map(int, fields[3::2]))
            starts = [k for k in batch if k not in active]
            free = capacity - sum(sizes[k] for k in active)
            for uid, arrival in list(pending.items()):
                if now - arrival >= deadline:
                    del pending[uid]
                    continue
                counts = stats[uid]
                if len(active) == slots:
                    counts["full"] += 1
                    continue
                if free < sizes[uid]:
                    counts["tight"] += 1
                    continue
                remaining = free
                for i, other in enumerate(starts, len(active) + 1):
                    remaining -= sizes[other]
                    if i == slots or remaining < sizes[uid]:
                        outcome = "older" if other < uid else "newer"
                        break
                else:
                    outcome = "idle"
                counts[outcome] += 1
                last[uid] = outcome
            active = set(batch)
    for uid, c in stats.items():
        reason = last.get(uid, "no_kv" if c["tight"] else "no_slot" if c["full"] else "no_round")
        yield dict(trace_id=uid, last=reason, full=c["full"], tight=c["tight"],
                   older=c["older"], newer=c["newer"], idle=c["idle"])


def analyze(root, binary, out):
    details, summary = [], []
    for name in ("dispatch", "turns", "replications"):
        source = root / name
        jobs, records = read(source, binary, turns=name=="turns", repeats=name=="replications")
        for b in records:
            trial, policy, budget = b["trial"], b["policy"], b["config"]["budget"]
            variant = budget if name=="dispatch" else policy
            log = (source/f"{trial}-{variant}.trace").read_text(encoding="ascii")
            expired = {r["trace_id"]:r for r in jobs if r["expired"] and
                       (r["trial"],r["policy"],r["budget"]) == (trial,policy,budget)}
            for row in explain(log, expired):
                job = expired[row["trace_id"]]
                if row["newer"] != len(job["displaced_by"].split()):
                    raise ValueError("resource accounting disagrees with overtaker log")
                details.append(dict(dataset=name, trial=trial, policy=policy, budget=budget,
                                    index=job["index"], cap=job["limit"], **row))
        for policy, budget in sorted({(j["policy"], j["budget"]) for j in jobs}):
            for cap in (32, 96, 256):
                group = [r for r in details if (r["dataset"],r["policy"],r["budget"],r["cap"])
                         == (name,policy,budget,cap)]
                counts = Counter(r["last"] for r in group)
                summary.append(dict(dataset=name,policy=policy,budget=budget,cap=cap,expired=len(group),
                                    **{k:counts[k] for k in CATEGORIES},
                                    ever_lost_to_newer=sum(r["newer"]>0 for r in group)))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"expired.csv",details)
    write_csv(out/"summary.csv",summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--replay",type=Path,default=Path("build-cpu/dispatch_replay"))
    args = cli.parse_args()
    analyze(Path(__file__).resolve().parents[1]/"results", args.replay, args.output)
