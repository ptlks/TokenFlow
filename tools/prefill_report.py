"""Audit periodic prefill experiments and export every client-visible gap."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from dashboard import quantile
from mixed_report import MODEL_SHA, write_csv
from prefill import DECODE_LIMIT, INJECTIONS, MODES, OFFSETS, PLAN, PROMPT_LIMIT, REPEAT, WARM, inputs
from slot_report import events,require

WIDTH=len(OFFSETS)
TOTAL=WARM+REPEAT*WIDTH
WINDOW_MS=1200


def observations(batch,trial,mode,steps):
    counts,rows=batch["counts"],batch["samples"]
    def check(ok,why):
        require(ok,f"{trial}-{mode}, repeat {batch['rep']}: {why}")
    check(len(rows)==WIDTH and counts["completed"]==WIDTH and not any(
        counts[k] for k in ("rejected","cancelled","write_overflows")),"incomplete episode")
    first=WARM+1+batch["rep"]*WIDTH
    check(len(steps)==counts["steps"] and min(r["low"] for r in steps)==first
          and max(r["high"] for r in steps)==first+WIDTH-1,"crossed episode boundary")
    check(sum(r["prefill"] for r in steps)==counts["prefill_tokens"]==sum(s["prompt"] for s in rows)
          and sum(r["decode"] for r in steps)==counts["decode_tokens"]==sum(
              s["tokens"]-(s["finish"]=="length") for s in rows),"input or decode count mismatch")
    check(sum(s["tokens"] for s in rows)==counts["tokens"],"inconsistent token totals")
    check(max(r["prefill"]+r["decode"] for r in steps)<=2048,"microbatch split")
    prefills=sum(r["width"]-r["decode"] for r in steps)
    if mode=="whole":
        check(prefills==WIDTH,"whole-prompt baseline split a prompt")
    elif mode=="fixed":
        check(prefills==sum((s["prompt"]+63)//64 for s in rows),"fixed chunk mismatch")
    else:
        check(all(r["prefill"]+r["decode"]<=64 for r in steps),"step quota exceeded")
    require(all(set(s["profile_id"] for s in rows[i:i+2])=={first+i,first+i+1}
                for i in range(0,WIDTH,2)),"wrong client pair")
    check(any(r["prefill"] and r["decode"]==2 and r["width"]>2 for r in steps),"no overlap")
    gaps,streams=[],[]
    for i,(s,offset,(item,cap)) in enumerate(zip(rows,OFFSETS,inputs(),strict=True)):
        check(s["index"]==i and s["id"]==item[0] and s["ok"] and s["status"]==200 and
              0<s["tokens"]<=cap and s["finish"]==("length" if s["tokens"]==cap else "stop"),
              "unexpected input or stream outcome")
        check(s["prompt"]==(32 if i<2 else 784),"tokenized length changed")
        chunks=s["chunks_ms"]
        check(len(chunks)==s["tokens"] and abs(chunks[0]-s["ttft_ms"])<.00001 and
              0<=s["lag_ms"] and 0<chunks[0]<=chunks[-1]<=s["e2e_ms"] and
              all(0<=a<=b for a,b in zip(chunks,chunks[1:])),"not one SSE text event per visible token")
        sent=offset*1000+s["lag_ms"]
        base=dict(mode=mode,trial=trial,rep=batch["rep"],stream=i+1)
        streams.append(dict(**base,role="background" if i<2 else "prompt",sent_ms=sent,
                            prompt=s["prompt"],output=s["tokens"],ttft_ms=s["ttft_ms"],
                            tpot_ms=s.get("tpot_ms"),e2e_ms=s["e2e_ms"]))
        if i>=2:
            continue
        check(len(chunks)>=2 and all(sent+chunks[0]<j*1000<sent+chunks[-1] for j in INJECTIONS),
              "background did not span all three arrivals")
        for k,(start,end) in enumerate(zip(chunks,chunks[1:]),2):
            gaps.append(dict(**base,token=k,end_ms=sent+end,gap_ms=end-start))
    for i in range(2,WIDTH):
        check(all(bg["sent_ms"]+bg["ttft_ms"]<streams[i]["sent_ms"]<bg["sent_ms"]+bg["e2e_ms"]
                  for bg in streams[:2]),"injection outside live response")
    return gaps,streams


def read(folder):
    reference=None
    all_gaps,all_streams,conditions=[],[],[]
    for t,mode in PLAN:
        tag=f"{t}-{mode}"
        b=json.loads((folder/(tag+".jsonl")).read_text(encoding="utf8"))
        cfg=b["config"]
        stamp=(cfg,b["gpu"]["name"],b["gpu"]["driver_version"])
        if reference is None:
            reference=stamp
        require(stamp==reference and b["trial"]==t and b["mode"]==mode and
                cfg["qwen.gguf"]==MODEL_SHA and cfg["workload"]=="periodic-pairs-v1" and
                cfg["offsets_s"]==list(OFFSETS) and cfg["max_batch"]==cfg["budget"]==8192 and
                cfg["microbatch"]==2048 and cfg["slots"]==4 and cfg["decode_limit"]==DECODE_LIMIT
                and cfg["prompt_limit"]==PROMPT_LIMIT and len(cfg["tokenflow"])==64,"changed settings")
        raw=(folder/(tag+".steps")).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==b["steps_sha256"],"step checksum")
        steps=list(events(raw.decode("ascii"),4,engine_slots=4,batch=8192,completed=TOTAL,
                          budget=64 if mode=="shared" else 0,arm=mode))
        pos=0
        while pos<len(steps) and steps[pos]["high"]<=WARM:
            pos+=1
        require(0<pos<len(steps) and [ep["rep"] for ep in b["bursts"]]==list(range(REPEAT)),
                "missing warm-up or episode")
        measured=steps[pos:]
        for ep in b["bursts"]:
            end=pos+ep["counts"]["steps"]
            gaps,streams=observations(ep,t,mode,steps[pos:end])
            pos=end
            all_gaps.extend(gaps)
            all_streams.extend(streams)
        require(pos==len(steps),"unmatched profile events")
        conditions.append(dict(trial=t,mode=mode,**b["gpu"],rounds=len(measured),
                               max_batch=max(s["prefill"]+s["decode"] for s in measured),
                               mixed_rounds=sum(bool(s["prefill"] and s["decode"]) for s in measured)))
    return all_gaps,all_streams,conditions


def interruptions(gaps,streams):
    # Each episode has three bursts. Use the same 1.2-second observation
    # window for each. Include the gap straddling the actual arrival.
    for trial,mode in PLAN:
        for rep in range(REPEAT):
            def here(r):
                return (r["trial"],r["mode"],r["rep"])==(trial,mode,rep)
            rows=[s for s in streams if here(s)]
            episode=[g for g in gaps if here(g)]
            by_stream={i:[g for g in episode if g["stream"]==i] for i in (1,2)}
            for j in range(len(INJECTIONS)):
                pair=rows[2+2*j:4+2*j]
                at=min(s["sent_ms"] for s in pair)
                end=max(s["sent_ms"]+s["ttft_ms"] for s in pair)
                if j+1<len(INJECTIONS):
                    next_at=min(r["sent_ms"] for r in rows[4+2*j:6+2*j])
                    require(at+WINDOW_MS<=next_at,"overlapping burst windows")
                for stream,events_in_stream in by_stream.items():
                    require(events_in_stream and events_in_stream[-1]["end_ms"]>=at+WINDOW_MS,
                            "background ended before burst window closed")
                    window=[r["gap_ms"] for r in events_in_stream if at<=r["end_ms"]<at+WINDOW_MS]
                    require(bool(window),"no live tokens in observation window")
                    yield dict(trial=trial,mode=mode,rep=rep,injection=j+1,stream=stream,
                               at_ms=at,until_both_ms=end-at,intervals=len(window),
                               max_gap_ms=max(window))


def paired_bursts(points):
    """Compare equal positions in the arrival schedule, independent of run order."""
    groups={}
    for p in points:
        key=(p["trial"],p["rep"],p["injection"])
        group=groups.setdefault(key,{})
        require(p["mode"] not in group,"duplicate burst")
        group[p["mode"]]=p
    expected={(trial,rep+1,j+1) for trial,_ in PLAN for rep in range(REPEAT)
              for j in range(len(INJECTIONS))}
    require(set(groups)==expected,"incomplete arrival schedule")
    for (trial,rep,j),group in sorted(groups.items()):
        require(set(group)==set(MODES),"missing or unknown prefill mode")
        row=dict(trial=trial,episode=rep,injection=j)
        for mode in MODES:
            row[mode+"_pause_ms"]=group[mode]["pause"]
            row[mode+"_until_both_ms"]=group[mode]["latency"]
        row["pause_saved_ms"]=group["fixed"]["pause"]-group["shared"]["pause"]
        row["extra_wait_ms"]=group["shared"]["latency"]-group["fixed"]["latency"]
        yield row


def table(gaps,streams):
    windows=list(interruptions(gaps,streams))
    for trial in (1,2,"all"):
        for mode in MODES:
            def selected(r):
                return trial in ("all",r["trial"]) and mode==r["mode"]
            samples=[s for s in streams if selected(s)]
            itl=[r["gap_ms"] for r in gaps if selected(r)]
            peaks=[r["max_gap_ms"] for r in windows if selected(r)]
            tpot=[r["tpot_ms"] for r in samples if r["role"]=="background"]
            ttft=[r["ttft_ms"] for r in samples if r["role"]=="prompt"]
            yield dict(trial=trial,mode=mode,background=len(tpot),long_inputs=len(ttft),intervals=len(itl),
                       itl_median_ms=quantile(itl,50),itl_p99_ms=quantile(itl,99),itl_max_ms=max(itl),
                       gaps_over_50ms=sum(x>50 for x in itl),tpot_mean_ms=mean(tpot),
                       windows=len(peaks),burst_max_median_ms=quantile(peaks,50),
                       tpot_p99_ms=quantile(tpot,99),ttft_p50_ms=quantile(ttft,50),
                       ttft_p95_ms=quantile(ttft,95),ttft_max_ms=max(ttft),
                       long_within_1s=sum(x<=1000 for x in ttft),max_lag_ms=max(s["sent_ms"]-
                            OFFSETS[s["stream"]-1]*1000 for s in samples))


def render(data,out):
    gaps,streams,conditions=data
    rows=list(table(gaps,streams))
    out.mkdir(exist_ok=True,parents=True)
    bursts=list(interruptions(gaps,streams))
    write_csv(out/"bursts.csv",bursts)
    # Pair the same two background streams and injected prompts before
    # applying thresholds. This is a joint burst outcome, not request/s.
    points=[]
    for a,b in zip(bursts[::2],bursts[1::2],strict=True):
        key=("mode","trial","rep","injection","at_ms","until_both_ms")
        require(all(a[k]==b[k] for k in key) and (a["stream"],b["stream"])==(1,2),"unpaired burst")
        points.append(dict(mode=a["mode"],trial=a["trial"],rep=a["rep"]+1,injection=a["injection"],
                           latency=a["until_both_ms"],pause=max(a["max_gap_ms"],b["max_gap_ms"])))
    write_csv(out/"paired.csv",list(paired_bursts(points)))
    template=Path(__file__).with_name("prefill.html").read_text(encoding="utf8")
    payload=json.dumps(points,allow_nan=False,separators=(",",":"))
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf8",newline="\n")
    for name,values in (("summary",rows),("streams",streams),("intervals",gaps),("conditions",conditions)):
        write_csv(out/(name+".csv"),values)
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    for r in render(read(args.source),args.output):
        if r["trial"]=="all":
            print("{mode}: max ITL {itl_max_ms:.1f} ms, P99 {itl_p99_ms:.1f} ms, TTFT P95 {ttft_p95_ms:.1f} ms".format(**r))
