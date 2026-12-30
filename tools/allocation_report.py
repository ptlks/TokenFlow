"""Audit the service's per-sequence token grants against client-visible outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from allocation import (ARMS, CONFIG, DECODE_LIMIT, FAMILIES, LIMIT, N, PLAN, SHAPES, WARM,
                        WINDOW_MS, episodes, layout, prepare, synthetic)
from dialogue import DIGEST
from mixed_report import MODEL_SHA, write_csv
from multiturn import BANDS, select
from slot_report import events, require


def reference(left,chunk,budget,turn):
    """Slow oracle. Reserve decodes, then deal out single tokens in circles."""
    if not budget:
        return {k:min(v,chunk) if v else -1 for k,v in left.items()}
    grants={k:0 if n else -1 for k,n in left.items()}
    order=[k for k,n in left.items() if n]
    available=budget-(len(left)-len(order))
    if order:
        head=turn%len(order)
        order=order[head:]+order[:head]
    while order and available:
        for k in order:
            grants[k]+=1
            available-=1
            if not available:
                break
        order=[k for k in order if grants[k]<left[k]]
    return grants


def audit_steps(samples,steps,arm,first_turn):
    """An active job must occur in every batch, up to and including its last sample."""
    chunk,budget=ARMS[arm]
    slots={s["profile_id"]:s for s in samples}
    require(len(slots)==N,"reused ID")
    prompt={k:s["prompt"] for k,s in slots.items()}
    cap={s["profile_id"]:DECODE_LIMIT if i<2 else LIMIT for i,s in enumerate(samples)}
    # The last prompt token emits sample 1. EOS is sampled but not streamed.
    total={k:prompt[k]+s["tokens"]-(s["finish"]=="length") for k,s in slots.items()}
    pos=dict.fromkeys(slots,0)
    for turn,step in enumerate(steps,first_turn):
        grants=step["grants"]
        require(grants.keys()<=slots.keys(),"crossed episode boundary")
        require(all(k in grants or p in (0,total[k]) for k,p in pos.items()),"job skipped while active")
        left={k:max(0,prompt[k]-pos[k]) for k in grants}
        require(grants==reference(left,chunk,budget,turn),f"wrong grant at step {turn}")
        for k,n in grants.items():
            pos[k]+=abs(n)
            require(pos[k]<=total[k],"grant after completion")
        require(sum(pos[k] for k in grants)==step["positions"] and
                sum(prompt[k]+cap[k] for k in grants)==step["reserved"],"KV accounting mismatch")
    require(pos==total,"incomplete per-job progress")


def check_client(s,i,first,expected):
    cap=DECODE_LIMIT if i<2 else LIMIT
    require(s["index"]==i and s["status"]==200 and s["ok"] and
            0<s["tokens"]<=cap and s["finish"]==("length" if s["tokens"]==cap else "stop"),
            "unexpected response")
    require(s["profile_id"] in first,"different pair at server")
    ts=s["chunks_ms"]
    require(ts and 0<ts[0]<=ts[-1]<=s["e2e_ms"] and abs(ts[0]-s["ttft_ms"])<1e-5 and
            all(a<=b for a,b in zip(ts,ts[1:])) and 0<=s["lag_ms"]<WINDOW_MS,
            "inconsistent SSE times")
    if i<2:
        require(len(ts)==s["tokens"]>=2 and s["tpot_ms"]>0,"not one event per background token")
    if expected:
        require((s["id"],s["lang"],s["turns"],s["prompt"])==expected,"unexpected synthetic input")
    else:
        require(s["lang"] in ("en","zh") and 3<=s["turns"]<=63 and s["turns"]%2==1,
                "incomplete conversation")


def episode(batch,steps,first,trial,arm,first_turn):
    samples=batch["samples"]
    counts=batch["counts"]
    family,rep=batch["family"],batch["rep"]
    tasks,offsets,sizes=prepare(list(synthetic()),rep)
    require(len(samples)==counts["completed"]==N and not any(
        counts[k] for k in ("write_overflows","cancelled","rejected")),"failed episode")
    require(counts["steps"]==len(steps) and sum(r["tokens"] for r in samples)==counts["tokens"]
            and sum(r["prefill"] for r in steps)==counts["prefill_tokens"]==sum(sizes if family=="synthetic"
                    else [s["prompt"] for s in samples])
            and sum(r["decode"] for r in steps)==counts["decode_tokens"],"counter mismatch")
    idx=2
    groups=[(0,2)]
    for _,_,indices in layout(rep):
        groups.append((idx,idx+len(indices)))
        idx+=len(indices)
    for start,end in groups:
        for i in range(start,end):
            item,_=tasks[i]
            expected=(item[0],item[1],1,sizes[i]) if family=="synthetic" or i<2 else None
            check_client(samples[i],i,range(first+start,first+end),expected)
    audit_steps(samples,steps,arm,first_turn)
    sent=[off*1000+s["lag_ms"] for off,s in zip(offsets,samples,strict=True)]
    background={s["profile_id"] for s in samples[:2]}
    for j,(_,shape,indices) in enumerate(layout(rep)):
        start,end=groups[j+1]
        pair=samples[start:end]
        ids={s["profile_id"] for s in pair}
        at=min(sent[start:end])
        require(all(t<at+WINDOW_MS for t in sent[start:end]) and
                (end==N or min(sent[end:])>=at+WINDOW_MS),"overlapping windows")
        wait=max(sent[i]+samples[i]["ttft_ms"] for i in range(start,end))-at
        for k,s in zip(indices,pair,strict=True):
            low,high=BANDS["long" if k!=4 else "short"]
            require(low<=s["prompt"]<=high,"out-of-band input")
        gaps=[]
        for t,s in zip(sent[:2],samples[:2],strict=True):
            ts=s["chunks_ms"]
            require(t+ts[0]<at and t+ts[-1]>=at+WINDOW_MS,"truncated background")
            obs=[b-a for a,b in zip(ts,ts[1:]) if at<=t+b<at+WINDOW_MS]
            require(obs,"no background gaps")
            gaps.extend(obs)
        rounds=[r for r in steps if any(r["grants"].get(k,0)>0 for k in ids)]
        require(rounds and all(all(r["grants"].get(k)==-1 for k in background) for r in rounds),
                "background not decoding during prefill")
        require(all(r["grants"].keys()<=background|ids for r in rounds),"previous prompt still running")
        require(sum(r["prefill"] for r in rounds)==sum(s["prompt"] for s in pair),
                "missing or overlapping prefill")
        yield dict(family=family,trial=trial,episode=rep+1,shape=shape,arm=arm,
                   input1=pair[0]["prompt"],input2=pair[1]["prompt"] if len(pair)>1 else 0,
                   first_ms=at,send_skew_ms=max(sent[start:end])-at,
                   max_itl_ms=max(gaps),until_all_ms=wait,ttft1_ms=pair[0]["ttft_ms"],
                   ttft2_ms=pair[1]["ttft_ms"] if len(pair)>1 else None,
                   prefill_rounds=len(rounds),both_rounds=sum(r["width"]-r["decode"]==2 for r in rounds),
                   peak_tokens=max(r["prefill"]+r["decode"] for r in rounds),
                   top_grant=max(max(r["grants"].values()) for r in rounds),
                   max_model_ms=max(r["model"] for r in rounds),
                   plan=[[max(0,r["grants"].get(s["profile_id"],0)) for s in pair]+
                         ([0] if len(pair)==1 else [])+[r["decode"],round(r["model"],3)]
                         for r in rounds],
                   out_tokens=sum(s["tokens"] for s in pair))



def read_run(path,trial,arm):
    name=f"{trial}-{arm}"
    record=json.loads((path/f"{name}.jsonl").read_text(encoding="utf8"))
    cfg=record["config"]
    require((record["trial"],record["arm"])==(trial,arm) and
            all(cfg.get(k)==v for k,v in CONFIG.items()) and
            (cfg["qwen.gguf"],cfg["data_sha256"],cfg["backend"],cfg["slots"],cfg["budget"])==
            (MODEL_SHA,DIGEST,"b13689",4,8192) and
            all(len(cfg[k])==64 for k in ("tokenizer_sha256","tokenflow")), "model or plan mismatch")
    raw=(path/f"{name}.steps").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==record["steps_sha256"],"step checksum")
    batches=record["bursts"]
    require([(b["family"],b["rep"]) for b in batches]==list(episodes(trial)),"unexpected episode order")
    chunk,budget=ARMS[arm]
    steps=list(events(raw.decode("ascii"),4,engine_slots=4,batch=8192,completed=WARM+N*len(batches),
                      budget=budget,chunk=chunk))
    offset=next((i for i,r in enumerate(steps) if r["high"]>WARM),0)
    require(offset>0,"missing warm-up or measurements")
    rows=[]
    for j,b in enumerate(batches):
        end=offset+b["counts"]["steps"]
        rows.extend(episode(b,steps[offset:end],WARM+1+j*N,trial,arm,offset))
        offset=end
    require(offset==len(steps),"unused profile records")
    return record,rows


def read(path,*,verify_data=False):
    reference=None
    inputs={}
    rows=[]
    conditions=[]
    blocks=select(12) if verify_data else None
    for trial,arm in PLAN:
        record,values=read_run(path,trial,arm)
        device=record["gpu"]
        stamp=(record["config"],device["name"],device["driver_version"])
        if reference is None:
            reference=stamp
        require(stamp==reference,"model or host changed")
        for batch in record["bursts"]:
            if blocks is not None and batch["family"]=="oasst":
                rep=batch["rep"]
                tasks,_,lengths=prepare(blocks[(trial-1)*3+rep],rep)
                for s,(item,_),n in zip(batch["samples"][2:],tasks[2:],lengths[2:],strict=True):
                    require((s["id"],s["lang"],s["turns"],s["prompt"])==
                            (item[0],item[1],len(item[2]),n),"unexpected OASST1 conversation")
            for i,s in enumerate(batch["samples"]):
                key=(trial,batch["family"],batch["rep"],i)
                item=(s["id"],s["lang"],s["turns"],s["prompt"])
                require(inputs.setdefault(key,item)==item,"unpaired questions")
        rows.extend(values)
        conditions.append(dict(trial=trial,arm=arm,**device,
            steps=sum(b["counts"]["steps"] for b in record["bursts"]),
            requests=sum(b["counts"]["completed"] for b in record["bursts"]),
            max_lag_ms=max(s["lag_ms"] for b in record["bursts"] for s in b["samples"])))
    ids=[v[0] for (_,family,_,i),v in inputs.items() if family=="oasst" and i>=2]
    require(len(set(ids))==len(ids),"duplicated conversation")
    return rows,conditions


def paired(rows):
    groups={}
    for r in rows:
        key=(r["family"],r["trial"],r["episode"],r["shape"])
        g=groups.setdefault(key,{})
        require(r["arm"] not in g,"duplicate arm")
        g[r["arm"]]=r
    for (family,trial,rep,shape),g in groups.items():
        require(set(g)==set(ARMS),"incomplete pair")
        fixed,shared=g["fixed31"],g["shared64"]
        result=dict(family=family,trial=trial,episode=rep,shape=shape)
        for metric in ("max_itl_ms","until_all_ms","prefill_rounds"):
            result[metric+"_delta"]=shared[metric]-fixed[metric]
        yield result


def summarize(rows,groups):
    for family in FAMILIES:
        for shape in SHAPES:
            sub=[g for g in groups if (g["family"],g["shape"])==(family,shape)]
            for arm in ARMS:
                a=[r for r in rows if (r["family"],r["shape"],r["arm"])==(family,shape,arm)]
                def mid(k):
                    return median(r[k] for r in a)
                def change(k):
                    return median(g[k+"_delta"] for g in sub) if arm=="shared64" else None
                yield dict(family=family,shape=shape,arm=arm,n=len(a),
                    rounds_median=mid("prefill_rounds"),peak_grant=max(r["top_grant"] for r in a),
                    max_itl_median_ms=mid("max_itl_ms"),worst_gap_ms=max(r["max_itl_ms"] for r in a),
                    until_all_median_ms=mid("until_all_ms"),worst_wait_ms=max(r["until_all_ms"] for r in a),
                    model_peak_median_ms=mid("max_model_ms"),max_itl_delta_ms=change("max_itl_ms"),
                    wait_delta_ms=change("until_all_ms"),
                    faster_than_fixed31=sum(g["until_all_ms_delta"]<0 for g in sub) if arm=="shared64" else None)


def render(data,out):
    rows,conditions=data
    comparisons=list(paired(rows))
    summary=list(summarize(rows,comparisons))
    out.mkdir(parents=True,exist_ok=True)
    flat=[{k:v for k,v in r.items() if k!="plan"} for r in rows]
    for key,values in (("bursts",flat),("conditions",conditions),("paired",comparisons),("summary",summary)):
        write_csv(out/(key+".csv"),values)
    template=Path(__file__).with_name("allocation.html").read_text(encoding="utf8")
    keys=("family","trial","episode","shape","arm","input1","input2","max_itl_ms","until_all_ms","plan")
    payload=json.dumps([{k:r[k] for k in keys} for r in rows],separators=(",",":"),allow_nan=False)
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf8",newline="\n")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true",help="verify source conversations with local tokenizer")
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data),args.output):
        if r["arm"]=="shared64":
            print("{family} {shape} vs fixed31: median paired wait {wait_delta_ms:+.1f} ms, "
                  "pause {max_itl_delta_ms:+.1f} ms".format(**r))
