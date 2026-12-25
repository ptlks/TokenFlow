"""Build a self-contained performance report from validated request traces."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean


def quantile(values, percent):
    return sorted(values)[ceil(len(values)*percent/100)-1] if values else None


def analyze(groups):
    rows = [sample for burst in groups for sample in burst["samples"]]
    ok = [sample for sample in rows if sample.get("ok")]
    elapsed = sum(burst["duration_ms"] for burst in groups)/1000
    tokens = sum(item["tokens"] for item in ok)
    summary = dict(policy=groups[0]["policy"], width=groups[0]["width"], limit=groups[0].get("limit",48), total=len(rows),
                   success=len(ok), tokens=tokens, seconds=elapsed, tok_s=tokens/elapsed,
                   req_s=len(ok)/elapsed, peak=max(item["peak"] for item in groups),
                   capped=sum(item["finish"]=="length" for item in ok),
                   lag_max=max(item["lag_ms"] for item in rows))
    for name in ("bypasses","opportunities","calibrated","blocked","cancelled","rejected"):
        summary[name] = sum(item["counts"][name] for item in groups)
    for key in ("e2e_ms","ttft_ms","wait_ms","tpot_ms","service_ms","prompt"):
        values = [row[key] for row in ok if key in row]
        summary[key+"_avg"] = mean(values) if values else None
        for percent in (50,95,99):
            summary[key+"_p"+str(percent)] = quantile(values,percent)
    return summary


def load(directory, policies, extended=False):
    signature = None
    reports = []
    trials = [(name,48) for name in policies]
    if extended:
        trials.append(("fcfs",256))
    for policy, limit in trials:
        suffix = "" if limit==48 else f"-{limit}"
        path = directory/f"oasst-{policy}{suffix}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        if len(records)!=20:
            raise ValueError(f"{path}: expected 20 bursts")
        for width in (8,24):
            groups = [item for item in records if item["width"]==width]
            if [item["offset"] for item in groups] != list(range(0,120,width)):
                raise ValueError(f"{path}: incomplete profile")
            for burst in groups:
                samples = burst["samples"]
                if len(samples)!=width or burst["policy"]!=policy or burst["duration_ms"]<=0 or burst.get("limit",48)!=limit:
                    raise ValueError("invalid burst")
                if sum(item.get("ok",False) for item in samples) != burst["counts"]["completed"]:
                    raise ValueError("inconsistent completion counts")
                if all(item.get("ok") for item in samples) and sum(item["tokens"] for item in samples)!=burst["counts"]["tokens"]:
                    raise ValueError("token count mismatch")
            rows = [sample for group in groups for sample in group["samples"]]
            ids = [(item["id"],item["lang"]) for item in rows]
            if [item["index"] for item in rows]!=list(range(120)) or len(set(ids))!=120:
                raise ValueError("duplicate or out-of-order inputs")
            if sum(lang=="zh" for _,lang in ids)!=60 or sum(lang=="en" for _,lang in ids)!=60:
                raise ValueError("incorrect language ratio")
            if signature is not None and signature!=ids:
                raise ValueError("unpaired workload")
            signature = ids
            reports.append(dict(summary=analyze(groups),groups=groups))
    return reports


def build(source, destination, policies, extended=False):
    reports = load(source,policies,extended)
    destination.mkdir(exist_ok=True,parents=True)
    with (destination/"summary.csv").open("w",encoding="utf8",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=reports[0]["summary"].keys())
        writer.writeheader()
        for report in reports:
            writer.writerow(report["summary"])
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    data = json.dumps(reports,ensure_ascii=True,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (destination/"index.html").write_text(template.replace("__REPORTS__",data),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("build"))
    parser.add_argument("--out",type=Path,default=Path("build/dashboard"))
    parser.add_argument("--extended",action="store_true")
    parser.add_argument("--policies",nargs="+",default=["fcfs","cooldown","sjf"])
    args = parser.parse_args()
    build(args.source,args.out,args.policies,args.extended)
