"""Validate caches against cold requests and full vs reused prompt accounting."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from dialogue import DIGEST
from mixed_report import MODEL_SHA, write_csv
from prefix_bench import ALIGNED_CONFIG,ALIGNED_PLAN,CACHE,CONFIG,LIMIT,N,PLAN,STAGES,histories
from slot_report import require


def checked(s,before,index,stage,on,alignment=1):
    require(s["stage"]==stage and s["index"]==index and s.get("ok") and s["status"]==200
            and s["lang"] in ("zh","en") and s["id"], "request or stage mismatch")
    require(0<s["tokens"]<=LIMIT and s["finish"]==("length" if s["tokens"]==LIMIT else "stop")
            and all(math.isfinite(s[k]) and s[k]>=0 for k in ("ttft_ms","e2e_ms","wait_ms","service_ms"))
            and 0<s["ttft_ms"]<=s["e2e_ms"] and len(s["output_sha256"])==64
            and all(x in "0123456789abcdef" for x in s["output_sha256"]), "invalid completion")
    reuse=s.get("reused_prompt_tokens",0)
    require(0<=reuse<s["prompt"],"must recompute last prompt token")
    require(reuse%alignment==0,"misaligned prefix")
    require(("reused_prompt_tokens" in s)==on,"incorrect prefix mode")
    if stage=="initial":
        require(256<=s["prompt"]<1024,"unexpected prior length")
    else:
        require(512<=s["prompt"]<=1024 and before and before["id"]==s["id"]
                and before["lang"]==s["lang"],"history mismatch")
        if stage=="followup":
            require(before["prompt"]<s["prompt"] and reuse<=before["prompt"],"invalid extension")
        else:
            require(s["prompt"]==before["prompt"],"prompt length changed")
    if not on or stage in ("initial","other"):
        require(reuse==0,"cross-key hit")
    if on and stage=="repeat":
        require(reuse==(s["prompt"]-1)//alignment*alignment,"unexpected repeat miss")
    c=s["counters"]
    require(c["completed"]==1 and not any(c[k] for k in ("cancelled","write_overflows","rejected",
            "prefix_fallbacks")) and c["prefix_lookups"]==int(on) and c["prefix_hits"]==int(reuse>0)
            and c["reused_prompt_tokens"]==reuse and c["prefill_tokens"]+reuse==s["prompt"]
            and c["decode_tokens"]==s["tokens"]-(s["finish"]=="length"),"cache/engine accounting")
    require((s["prompt"]<=s["idle"]<=CACHE if on else s["idle"]==0),"invalid idle KV")
    return reuse


def read(path,*,verify_data=False):
    cfg=None
    seen=set()
    data={}
    conditions=[]
    source=histories() if verify_data else None
    aligned=(path/"1-aligned.jsonl").exists()
    expected=ALIGNED_CONFIG if aligned else CONFIG
    for trial,mode in (ALIGNED_PLAN if aligned else PLAN):
        b=json.loads((path/f"{trial}-{mode}.jsonl").read_text(encoding="utf8"))
        gpu=b["gpu"]
        c=b["config"]
        key=(c,gpu["name"],gpu["driver_version"])
        if cfg is None:
            cfg=key
        require((b["trial"],b["mode"])==(trial,mode) and key==cfg and
                all(c.get(k)==v for k,v in expected.items()) and (c["qwen.gguf"],c["data_sha256"],
                c["backend"],c["slots"],c["budget"])==(MODEL_SHA,DIGEST,"b13689",4,8192)
                and len(c["tokenflow"])==len(c["tokenizer_sha256"])==64,"wrong setup")
        rows=b["samples"]
        require(len(rows)==len(STAGES)*N,"missing requests")
        for j,s in enumerate(rows):
            idx=(trial-1)*N+j//len(STAGES)
            stage=STAGES[j%len(STAGES)]
            checked(s,rows[j-1] if j else None,idx,stage,mode!="off",64 if mode=="aligned" else 1)
            if mode=="off" and stage=="initial":
                require(s["id"] not in seen,"duplicate conversation")
                seen.add(s["id"])
            if source is not None:
                item,n0,n=source[idx]
                require((s["id"],s["lang"],s["prompt"])==(item[0],item[1],n0 if stage=="initial" else n),
                        "unexpected OASST1 conversation")
            data.setdefault((trial,idx,stage),{})[mode]=s
        conditions.append(dict(trial=trial,mode=mode,**gpu,requests=len(rows),
            evictions=sum(s["counters"]["prefix_evictions"] for s in rows),
            max_idle=max(s["idle"] for s in rows)))
    pairs=[]
    for (trial,idx,stage),d in data.items():
        for mode in (("on","aligned") if aligned else ("on",)):
            off,on=d["off"],d[mode]
            require(all(on[k]==off[k] for k in ("id","lang","prompt")),"mismatched requests")
            row=dict(trial=trial,history=idx+1,stage=stage,prompt=on["prompt"],
                     reused=on["reused_prompt_tokens"],evaluated=on["counters"]["prefill_tokens"],
                     off_ms=off["ttft_ms"],on_ms=on["ttft_ms"],saved_ms=off["ttft_ms"]-on["ttft_ms"],
                     same_output=int((off["output_sha256"],off["finish"])==
                                     (on["output_sha256"],on["finish"])))
            if aligned:
                row["mode"]=mode
                require(d["aligned"]["reused_prompt_tokens"]==
                        d["on"]["reused_prompt_tokens"]//64*64,"unexpected alignment loss")
            pairs.append(row)
    return pairs,conditions


def render(data,out):
    pairs,conditions=data
    summary=[]
    keys=[(stage,mode) for stage in STAGES for mode in (("on","aligned") if "mode" in pairs[0] else (None,))]
    for stage,mode in keys:
        g=[s for s in pairs if s["stage"]==stage and s.get("mode")==mode]
        summary.append(dict(stage=stage,n=len(g),hits=sum(r["reused"]>0 for r in g),
            prompt_tokens=sum(r["prompt"] for r in g),reused_tokens=sum(r["reused"] for r in g),
            evaluated_tokens=sum(r["evaluated"] for r in g),same_output=sum(r["same_output"] for r in g),
            off_median_ms=median(s["off_ms"] for s in g),on_median_ms=median(s["on_ms"] for s in g),
            saved_median_ms=median(s["saved_ms"] for s in g),faster=sum(r["saved_ms"]>0 for r in g)))
        if mode:
            summary[-1]["mode"]=mode
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("paired",pairs),("conditions",conditions),("summary",summary)):
        write_csv(out/(name+".csv"),rows)
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--verify-data",action="store_true",help="verify source IDs and tokenization with local OASST1/model")
    args=cli.parse_args()
    for r in render(read(args.source,verify_data=args.verify_data),args.output):
        print(r.get("mode","on"),"{stage}: TTFT {off_median_ms:.1f} -> {on_median_ms:.1f} ms, "
              "identical output {same_output}/{n}".format(**r))
