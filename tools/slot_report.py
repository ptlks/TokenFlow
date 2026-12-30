"""Join isolated inference-thread timings with the original 120 OASST1 prompts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from dashboard import analyze, load, quantile
from mixed_report import MODEL_SHA, rounded, write_csv
from profile_slots import DIGEST, LIMIT, PLAN, SEED

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("prepare","choose","pack","model","finish")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def events(text, slots, *, engine_slots=8, batch=512, completed=264, budget=0, arm=None, chunk=None):
    lines = text.splitlines()
    header=f"P2 {slots} {engine_slots} {batch} {budget}" if budget else f"P1 {slots} {engine_slots} {batch}"
    if arm is not None:
        header=f"P3 {slots} {engine_slots} {batch} 2048 {arm} {budget}"
    if chunk is not None:
        header=f"P4 {slots} {engine_slots} {batch} 2048 {chunk} {budget}"
    require(lines and lines[0]==header, "profile settings changed")
    require(lines[-1]==f"Z {len(lines)-2} {completed} 0", "incomplete profile")
    previous = 0.
    for line in lines[1:-1]:
        f=line.split()
        require(len(f)>=15 and f[0]=="R","invalid step")
        low,high,width,prefill,decode,reserved,positions=map(int,f[1:8])
        require(len(f)==15+(2*width if chunk is not None else 0),"invalid step length")
        start,*times,cpu=map(float,f[8:15])
        require(all(math.isfinite(x) and x>=0 for x in (start,*times,cpu))
                and start>=previous-1e-5 and sum(times)>0,"invalid clock")
        require(1<=low<=high<=completed and 1<=width<=min(slots,high-low+1)
                and 0<=decode<=width and width-decode<=prefill<=(width-decode)*(batch if arm=="whole" else budget or 64)
                and prefill+decode<=(budget or batch)
                and 0<positions<=reserved<=8192, "invalid occupancy")
        previous=start+sum(times)
        row=dict(low=low,high=high,width=width,prefill=prefill,decode=decode,positions=positions,
                 reserved=reserved,ms=sum(times),worker_cpu=cpu,**dict(zip(PHASES,times,strict=True)))
        if chunk is not None:
            grants=dict(zip(map(int,f[15::2]),map(int,f[16::2]),strict=True))
            require(len(grants)==width and min(grants)==low and max(grants)==high
                    and all(n==-1 or 1<=n<=(budget or chunk) for n in grants.values())
                    and sum(n for n in grants.values() if n>0)==prefill
                    and sum(n==-1 for n in grants.values())==decode,"invalid per-request grants")
            row["grants"]=grants
        yield row


def reference():
    groups=load(ROOT/"results/dialogue",["fcfs"])[0]["groups"]
    return [(s["id"],s["lang"],s["prompt"]) for b in groups for s in b["samples"]]


def read(folder):
    reference_rows=reference()
    cfg=gpu=None
    bursts=[]
    for trial,slots in PLAN:
        tag=f"{trial}-{slots}"
        record=json.loads((folder/(tag+".jsonl")).read_text(encoding="utf8"))
        device=record["gpu"]
        key=(device["name"],device["driver_version"])
        if cfg is None:
            cfg,gpu=record["config"],key
            require((cfg["budget"],cfg["engine_slots"],cfg["max_batch_tokens"],cfg["seed"],
                     cfg["limit"],cfg["policy"],cfg["data_sha256"],cfg["qwen.gguf"],cfg["backend"])
                    ==(8192,8,512,SEED,LIMIT,"fcfs",DIGEST,MODEL_SHA,"b13689")
                    and len(cfg["tokenflow"])==64,"model or settings changed")
        require((record["trial"],record["slots"],record["config"],key)==(trial,slots,cfg,gpu),
                "inconsistent profile")
        raw=(folder/(tag+".steps")).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==record["steps_sha256"],"profile checksum")
        steps=list(events(raw.decode("ascii"),slots))
        schedule=[(w,i) for w in ((8,24) if trial==1 else (24,8)) for i in range(0,120,w)]
        require([(b["width"],b["offset"]) for b in record["bursts"]]==schedule,"missing bursts")
        position=0
        while position<len(steps) and steps[position]["high"]<=24:
            position+=1
        require(position>0,"missing warm-up")
        first=25
        for b in record["bursts"]:
            n,i,rows,c=b["width"],b["offset"],b["samples"],b["counts"]
            require(len(rows)==n and b["policy"]=="fcfs" and b["limit"]==LIMIT
                    and sorted(s["profile_id"] for s in rows)==list(range(first,first+n)),
                    "request IDs or output cap")
            require([(s["id"],s["lang"],s["prompt"]) for s in rows]==reference_rows[i:i+n],
                    "question identity or order")
            for index,s in enumerate(rows,i):
                require(s["ok"] and s["status"]==200 and s["index"]==index and s["skips"]==0
                        and 0<=s["wait_ms"]<=s["ttft_ms"]<=s["e2e_ms"] and s["lag_ms"]>=0
                        and 0<s["tokens"]<=LIMIT and s["finish"]==("length" if s["tokens"]==LIMIT else "stop"),
                        "invalid completion")
            elapsed=max(s["lag_ms"]+s["e2e_ms"] for s in rows)-min(s["lag_ms"] for s in rows)
            require(abs(b["duration_ms"]-elapsed)<.001 and c["completed"]==n and
                    not any(c[k] for k in ("cancelled","rejected","reorders","bypasses"))
                    and sum(s["tokens"] for s in rows)==c["tokens"],"burst totals")
            rounds=steps[position:position+c["steps"]]
            require(rounds and len(rounds)==c["steps"] and min(r["low"] for r in rounds)==first
                    and max(r["high"] for r in rounds)==first+n-1,"profile burst boundaries")
            require(sum(r["prefill"] for r in rounds)==sum(s["prompt"] for s in rows)
                    and sum(r["decode"] for r in rounds)==sum(s["tokens"]-(s["finish"]=="length") for s in rows)
                    and sum(r["width"] for r in rounds)==sum((s["prompt"]+63)//64+s["tokens"]-
                                                               (s["finish"]=="length") for s in rows),
                    "profile disagrees with prompt and decode lengths")
            bursts.append(dict(b,trial=trial,slots=slots,rounds=rounds,device=device))
            position+=len(rounds)
            first+=n
        require(position==len(steps),"unmatched steps")
    return bursts


def summarize(group,trial):
    r=analyze(group)
    steps=[step for b in group for step in b["rounds"]]
    samples=sorted((s for b in group for s in b["samples"]),key=lambda s:s["ttft_ms"])
    tail=samples[math.ceil(.95*len(samples))-1]
    worker=sum(s["ms"] for s in steps)
    slots=group[0]["slots"]
    decode=[s for s in steps if s["prefill"]==0 and s["width"]==slots]
    require(decode,"no full decode steps")
    return dict(trial=trial,slots=slots,clients=r["width"],n=r["total"],tokens=r["tokens"],
                tokens_s=r["tok_s"],req_s=r["req_s"],lag_max_ms=r["lag_max"],rounds=len(steps),
                ttft_p50=r["ttft_ms_p50"],ttft_p95=r["ttft_ms_p95"],ttft_p99=r["ttft_ms_p99"],
                wait_p95=r["wait_ms_p95"],tail_index=tail["index"]+1,tail_trial=next(
                    b["trial"] for b in group if any(s is tail for s in b["samples"])),
                tail_wait=tail["wait_ms"],tail_other=tail["ttft_ms"]-tail["wait_ms"],
                e2e_p95=r["e2e_ms_p95"],tpot_mean=r["tpot_ms_avg"],tpot_p95=r["tpot_ms_p95"],
                active_avg=sum(s["width"]*s["ms"] for s in steps)/worker,
                full_pct=100*sum(s["ms"] for s in steps if s["width"]==slots)/worker,
                peak_positions=max(s["positions"] for s in steps),
                peak_reserved=max(s["reserved"] for s in steps),
                full_decode_n=len(decode),full_decode_ms=mean(s["ms"] for s in decode),
                worker_ms=worker,thread_clock_ms=sum(s["worker_cpu"] for s in steps),
                **{k+"_pct":100*sum(s[k] for s in steps)/worker for k in PHASES},
                schedule_us_p95=1000*quantile([s["choose"] for s in steps],95))


def render(bursts,out):
    rows=[summarize([b for b in bursts if b["width"]==w and b["slots"]==n
                     and trial in ("all",b["trial"])],trial)
          for trial in (1,2,"all") for n in (2,4,8) for w in (8,24)]
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"summary.csv",rows)
    env=[dict(trial=b["trial"],slots=b["slots"],width=b["width"],**b["device"])
         for b in bursts if b["offset"]==0]
    write_csv(out/"conditions.csv",env)
    template=Path(__file__).with_name("slots.html").read_text(encoding="utf8")
    data=json.dumps(list(map(rounded,rows)),allow_nan=False,separators=(",",":"))
    (out/"index.html").write_text(template.replace("/*DATA*/",data),encoding="utf8",newline="\n")
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    for row in render(read(args.source),args.output):
        if row["trial"]=="all":
            print("{slots} slots, {clients} clients: {tokens_s:.1f} tok/s, P95 {ttft_p95:.1f} ms".format(**row))
