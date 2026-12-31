"""Validate and summarize paired open/serial/prefix-defer replays."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean

SEED=20261231
SIZES=(1,2,4,5,6,6)
RATE=6.0
TRIALS=(1,2,3,4)
WIDTH=sum(SIZES)*2
LIMIT=24
CACHE=4096
SLOTS=8
TARGET_TTFT=500
TARGET_TPOT=25
MODEL_SHA="626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
DIGEST="286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c"
BACKEND="b13689"
PHASES=("inbox_ms","tokenize_ms","queue_ms","first_text_service_ms")
EXIT_REASONS=("completed","timeout","cancelled","revised")
DEFER_REASONS=("none","batch","over_cap","low_gain","revised","timeout","completed","cancelled")
DEFER_COUNTERS=("prefix_deferred","prefix_defer_timeout","prefix_defer_completed",
                "prefix_defer_hits","prefix_defer_cancelled","prefix_defer_over_cap",
                "prefix_defer_low_gain","prefix_defer_revised")
HEX="0123456789abcdef"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def schedule(trial,rate=RATE):
    # Keep this identical to history_load.schedule.
    clock=random.Random(SEED+trial)
    rng=random.Random(SEED*2+trial)
    ids=list(range(sum(SIZES)))
    rng.shuffle(ids)
    sizes=list(SIZES)
    rng.shuffle(sizes)
    at=0.
    pos=0
    for n in sizes:
        sessions=ids[pos:pos+n]
        pos+=n
        for turns in (3,5):
            for session in sessions:
                yield session,turns,n,at
                at+=clock.expovariate(rate)


def expected_config(defer_ms):
    return dict(seed=SEED,data_sha256=DIGEST,slots=SLOTS,budget=8192,
                model="Qwen2.5-3B-Instruct-Q4_K_M",backend=BACKEND,
                workload="history-prefix-defer-v1",sizes=list(SIZES),policy="fcfs",
                limit=LIMIT,engine_slots=8,batch=512,ttft_ms=TARGET_TTFT,
                tpot_ms=TARGET_TPOT,request_timing=True,rate=RATE,cache=CACHE,
                prefix_defer_ms=defer_ms)


def quantile(values,percent):
    xs=sorted(values)
    if not xs:
        return None
    return xs[max(1,math.ceil(len(xs)*percent/100))-1]


def is_number(value):
    return type(value) in (int,float) and math.isfinite(value)


def is_sha256(value):
    return isinstance(value,str) and len(value)==64 and all(c in HEX for c in value)


def timing(sample):
    t=sample.get("timing_v1")
    require(isinstance(t,dict),"missing timing_v1")
    counts=("prefill_tokens","decode_tokens","prefill_rounds","decode_rounds","first_text_rounds")
    required=(*PHASES,*counts,"first_text_server_ms","model_batch_ms","first_text_model_batch_ms")
    require(all(k in t for k in required),"missing timing value")
    require(all(is_number(t[k]) and t[k]>=0 for k in required),"invalid timing value")
    require(all(type(t[k]) is int for k in counts),"noninteger token or round count")
    reused=sample.get("reused_prompt_tokens")
    require(type(reused) is int and 0<=reused<sample["prompt"] and reused%64==0,
            "invalid reused prompt tokens")
    require(t["prefill_tokens"]==sample["prompt"]-reused
            and t["decode_tokens"]==sample["tokens"]-(sample["finish"]=="length"),
            "per-request token accounting")
    rounds=t["prefill_rounds"]+t["decode_rounds"]
    require(t["prefill_tokens"]>=t["prefill_rounds"]>0
            and t["decode_tokens"]==t["decode_rounds"]
            and t["prefill_rounds"]<=t["first_text_rounds"]<=rounds,
            "invalid request progress")
    require(t["prefill_rounds"]==(t["prefill_tokens"]+63)//64,"wrong prefill chunk count")
    require(abs(t["inbox_ms"]+t["tokenize_ms"]+t["queue_ms"]-sample["wait_ms"])<1e-4,
            "waiting phases do not sum to admission time")
    require(abs(sum(t[k] for k in PHASES)-t["first_text_server_ms"])<1e-4,
            "first-text phases do not sum")
    require(t["first_text_model_batch_ms"]<=min(t["first_text_service_ms"],t["model_batch_ms"])+1e-4
            and t["model_batch_ms"]<=sample["service_ms"]+1e-4
            and t["first_text_server_ms"]<=sample["ttft_ms"]+.2
            and t["first_text_service_ms"]<=sample["service_ms"]+1e-4,
            "inconsistent timing bounds")
    require(sample["wait_ms"]+sample["service_ms"]<=sample["e2e_ms"]+.2,
            "server exceeds client duration")
    return t


def check_completion(s):
    require(s.get("ok") is True and s.get("status")==200,"failed request")
    require(type(s.get("prompt")) is int and s["prompt"]>0,"invalid prompt length")
    require(type(s.get("tokens")) is int and 2<=s["tokens"]<=LIMIT,"invalid output length")
    require(s.get("finish")==("length" if s["tokens"]==LIMIT else "stop"),"invalid finish reason")
    require(is_sha256(s.get("output_sha256")),"invalid output hash")
    require(all(is_number(s.get(k)) and s[k]>=0 for k in
                ("lag_ms","ttft_ms","wait_ms","e2e_ms","service_ms","tpot_ms")),
            "invalid client timing")
    require(0<s["ttft_ms"]<=s["e2e_ms"] and s["e2e_ms"]>0 and s["service_ms"]>0,
            "invalid response timing")
    require(0<s["tpot_ms"]<=s["service_ms"],"invalid time per token")
    return timing(s)


def defer_event(sample,arm,defer_arm,queue_ms,reused):
    if arm!=defer_arm:
        require("prefix_defer_v1" not in sample,"unexpected prefix_defer_v1 event")
        return dict(defer_reason=None,defer_ms=0.,overrun_ms=0.,parent_hit=0,
                    remaining_ms=None,saving_ms=None)
    require("prefix_defer_v1" in sample,"missing prefix_defer_v1 event")
    event=sample["prefix_defer_v1"]
    require(isinstance(event,dict),"invalid prefix_defer_v1 event")
    reason=event.get("reason")
    require(reason in DEFER_REASONS,"invalid prefix_defer_v1 reason")
    defer_ms=event.get("defer_ms")
    overrun=event.get("overrun_ms")
    parent=event.get("parent_hit")
    require(is_number(defer_ms) and defer_ms>=0,"invalid defer_ms")
    require(is_number(overrun) and overrun>=0,"negative or invalid overrun_ms")
    require(type(parent) is bool,"invalid parent_hit")
    require(defer_ms<=queue_ms+1e-6,"defer_ms exceeds queue_ms")
    if parent:
        require(reason=="completed" and reused>0,"parent_hit without completed reuse")
    has_remaining="remaining_ms" in event
    has_saving="saving_ms" in event
    require(has_remaining==has_saving,"incomplete prefix_defer_v1 estimate")
    remaining=saving=None
    if has_remaining:
        remaining,saving=event["remaining_ms"],event["saving_ms"]
        require(is_number(remaining) and remaining>=0
                and is_number(saving) and saving>=0,
                "invalid prefix_defer_v1 estimate")
    return dict(defer_reason=reason,defer_ms=float(defer_ms),overrun_ms=float(overrun),
                parent_hit=int(parent),remaining_ms=remaining,saving_ms=saving)


def source_histories():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from prefix_bench import histories
    return histories()


def read(source,*,defer_ms=300,verify_data=False):
    require(type(defer_ms) is int and 1<=defer_ms<=1000,"--defer-ms must be in 1..1000")
    defer_arm=f"defer{defer_ms}"
    arms=("open","serial",defer_arm)
    blocks=source_histories() if verify_data else None
    identity={}
    config_ref=gpu_ref=None
    prefix_defer_v2=False
    rows,conditions=[],[]
    counters_by_run={}
    for trial in TRIALS:
        ref=list(schedule(trial))
        for arm in arms:
            path=source/f"{trial}-{arm}-6.jsonl"
            lines=[line for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
            require(len(lines)==1,f"{path.name}: expected one JSONL record")
            b=json.loads(lines[0])
            cfg=b.get("config")
            gpu=b.get("gpu")
            expected=expected_config(defer_ms)
            if "prefix_defer_v2" in (cfg or {}):
                require(type(cfg["prefix_defer_v2"]) is bool,"invalid prefix_defer_v2")
                expected["prefix_defer_v2"]=cfg["prefix_defer_v2"]
            require(isinstance(cfg,dict) and set(cfg)==set(expected)|{"qwen.gguf","tokenflow"},
                    "configuration keys changed")
            require(all(cfg.get(k)==v for k,v in expected.items()),
                    "configuration changed")
            require(cfg.get("qwen.gguf")==MODEL_SHA and cfg.get("data_sha256")==DIGEST
                    and cfg.get("backend")==BACKEND
                    and isinstance(cfg.get("tokenflow"),str) and len(cfg["tokenflow"])==64
                    and all(c in "0123456789abcdef" for c in cfg["tokenflow"]),
                    "binary or data fingerprint changed")
            require(isinstance(gpu,dict) and gpu.get("name") and gpu.get("driver_version"),
                    "missing GPU information")
            if config_ref is None:
                config_ref=cfg
                gpu_ref=(gpu["name"],gpu["driver_version"])
                prefix_defer_v2=bool(cfg.get("prefix_defer_v2",False))
            require(cfg==config_ref,"configuration changed between runs")
            require((gpu["name"],gpu["driver_version"])==gpu_ref,
                    "device or driver changed between runs")
            require((b.get("trial"),b.get("arm"),b.get("slots"),b.get("rate"))
                    ==(trial,arm,SLOTS,RATE),"wrong design or arm")
            samples=b.get("samples")
            require(isinstance(samples,list) and len(samples)==len(ref)==WIDTH,
                    "missing arrivals")
            starts={}
            arm_rows=[]
            for i,(s,(session,turns,n,at)) in enumerate(zip(samples,ref,strict=True)):
                require((s.get("index"),s.get("session"),s.get("turns"),s.get("group"))
                        ==(i,session,turns,n) and abs(s.get("at_ms",-1)-at*1000)<1e-6,
                        "wrong schedule or request order")
                t=check_completion(s)
                planned_ms=s["at_ms"]
                held=0.
                if arm=="serial" and turns==5:
                    prior,prior_end=starts[session]
                    held=max(0.,prior_end-planned_ms)
                else:
                    prior=None
                lag=s["lag_ms"]
                extra=lag-held
                require(-1e-6<=extra<1000,"invalid client delay")
                sent_ms=planned_ms+lag
                reused=s["reused_prompt_tokens"]
                if turns==3:
                    require(session not in starts and reused==0,"cross-session reuse")
                    starts[session]=(s,sent_ms+s["e2e_ms"])
                else:
                    require(session in starts,"missing initial turn")
                    prior=starts[session][0]
                    require((prior["id"],prior["lang"])==(s["id"],s["lang"]),
                            "history identity changed")
                    if reused:
                        require(prior.get("ok") and reused<=prior["prompt"],
                                "impossible prefix length")
                if blocks is not None:
                    item,first,second=blocks[session]
                    require((s["id"],s["lang"],s["prompt"])
                            ==(item[0],item[1],first if turns==3 else second),
                            "unexpected OASST1 conversation")
                key=(session,turns)
                sig=(s["id"],s["lang"],s["prompt"])
                require(identity.setdefault(key,sig)==sig,"unpaired diagnostic requests")
                event=defer_event(s,arm,defer_arm,t["queue_ms"],reused)
                planned_ttft=lag+s["ttft_ms"]
                planned_e2e=lag+s["e2e_ms"]
                met=int(s["tokens"]>1 and s["ttft_ms"]<=TARGET_TTFT
                        and s["tpot_ms"]<=TARGET_TPOT)
                planned_met=int(planned_ttft<=TARGET_TTFT
                                and s["tpot_ms"]<=TARGET_TPOT)
                require(planned_met<=met,"unexpected SLO gain from adding lag")
                arm_rows.append(dict(
                    trial=trial,arm=arm,index=i,session=session,turns=turns,group=n,
                    id=s["id"],lang=s["lang"],prompt=s["prompt"],output=s["tokens"],
                    output_sha256=s["output_sha256"],
                    planned_ms=planned_ms,sent_ms=sent_ms,lag_ms=lag,held_ms=held,
                    send_overhead_ms=extra,ttft_ms=s["ttft_ms"],tpot_ms=s["tpot_ms"],
                    wait_ms=s["wait_ms"],service_ms=s["service_ms"],e2e_ms=s["e2e_ms"],
                    reused=reused,prefill_tokens=t["prefill_tokens"],
                    decode_tokens=t["decode_tokens"],queue_ms=t["queue_ms"],
                    first_text_service_ms=t["first_text_service_ms"],
                    prefill_rounds=t["prefill_rounds"],decode_rounds=t["decode_rounds"],
                    planned_ttft_ms=planned_ttft,planned_e2e_ms=planned_e2e,
                    met=met,planned_met=planned_met,prefix_defer_v2=prefix_defer_v2,**event))
            counters=b.get("counters")
            required_counters=("prefill_tokens","decode_tokens","completed","cancelled",
                               "rejected","write_overflows","prefix_hits","prefix_lookups",
                               "reused_prompt_tokens","prefix_evictions","prefix_fallbacks",
                               "tokens","queue_full","steps")
            require(isinstance(counters,dict) and all(k in counters for k in required_counters),
                    "missing engine counters")
            complete=[s for s in samples if s.get("ok")]
            require(counters["completed"]==len(complete)==WIDTH
                    and counters["rejected"]==counters["queue_full"]==0
                    and not any(counters[k] for k in ("cancelled","write_overflows","prefix_fallbacks"))
                    and counters["tokens"]==sum(r["output"] for r in arm_rows)
                    and counters["decode_tokens"]==sum(r["decode_tokens"] for r in arm_rows)
                    and counters["prefill_tokens"]==sum(r["prefill_tokens"] for r in arm_rows)
                    and counters["reused_prompt_tokens"]==sum(r["reused"] for r in arm_rows)
                    and counters["prefix_hits"]==sum(r["reused"]>0 for r in arm_rows)
                    and counters["prefix_lookups"]==WIDTH
                    and counters["prefill_tokens"]+counters["reused_prompt_tokens"]
                    ==sum(r["prompt"] for r in arm_rows),
                    "engine totals disagree")
            require(type(b.get("final_idle")) is int and 0<=b["final_idle"]<=CACHE,
                    "invalid idle KV")
            require(is_number(b.get("peak_reserved")) and 0<b["peak_reserved"]<=8192,
                    "invalid peak KV")
            steps=counters["steps"]
            rounds=[r["prefill_rounds"]+r["decode_rounds"] for r in arm_rows]
            require(type(steps) is int and max(rounds)<=steps<=sum(rounds)<=steps*SLOTS,
                    "impossible model batch width")
            dc=b.get("defer_counters")
            require(isinstance(dc,dict) and set(dc)==set(DEFER_COUNTERS),
                    "missing or unexpected defer counters")
            require(all(type(v) is int and v>=0 for v in dc.values()),
                    "invalid defer counter")
            if arm==defer_arm:
                counts=Counter(r["defer_reason"] for r in arm_rows if r["defer_reason"] in EXIT_REASONS)
                require(sum(counts.values())==dc["prefix_deferred"],
                        "prefix_deferred disagrees with request states")
                for reason in EXIT_REASONS:
                    require(counts[reason]==dc["prefix_defer_"+reason],
                            f"prefix_defer_{reason} disagrees with request states")
                require(sum(r["parent_hit"] for r in arm_rows)==dc["prefix_defer_hits"],
                        "parent_hit total disagrees with prefix_defer_hits")
                require(dc["prefix_defer_over_cap"]>=sum(r["defer_reason"]=="over_cap"
                                                          for r in arm_rows),
                        "prefix_defer_over_cap below observed over_cap")
                require(dc["prefix_defer_low_gain"]>=sum(r["defer_reason"]=="low_gain"
                                                         for r in arm_rows),
                        "prefix_defer_low_gain below observed low_gain")
            else:
                require(all(v==0 for v in dc.values()),
                        "unexpected defer counters without defer")
            counters_by_run[(trial,arm)]=dc
            rows.extend(arm_rows)
            condition=dict(trial=trial,arm=arm,slots=SLOTS)
            for field in ("name","driver_version","memory.used","temperature.gpu"):
                condition[field]=gpu.get(field)
            condition.update(steps=steps,mean_active=sum(rounds)/steps,
                             peak_reserved=b["peak_reserved"],
                             evictions=counters["prefix_evictions"],
                             max_lag_ms=max(r["lag_ms"] for r in arm_rows))
            condition.update({k:dc[k] for k in DEFER_COUNTERS})
            conditions.append(condition)
    require(len({identity[(session,3)][0] for session in range(WIDTH//2)})==WIDTH//2,
            "duplicate history")
    for session in range(WIDTH//2):
        first,second=identity[(session,3)],identity[(session,5)]
        require((first[0],first[1])==(second[0],second[1]) and second[2]>first[2],
                "history identity changed between turns")
    by_run={(r["trial"],r["arm"],r["index"]):r for r in rows}
    paired=[]
    for trial in TRIALS:
        for i in range(WIDTH):
            a=by_run[(trial,"open",i)]
            b=by_run[(trial,"serial",i)]
            d=by_run[(trial,defer_arm,i)]
            require(all(a[k]==b[k]==d[k] for k in
                        ("session","turns","group","planned_ms","id","lang","prompt")),
                    "mismatched follow-up schedules or input identity")
            paired.append(dict(
                trial=trial,index=i,session=a["session"],turns=a["turns"],group=a["group"],
                planned_ms=a["planned_ms"],prompt=a["prompt"],
                open_planned_ttft_ms=a["planned_ttft_ms"],
                serial_planned_ttft_ms=b["planned_ttft_ms"],
                defer_planned_ttft_ms=d["planned_ttft_ms"],
                open_reused=a["reused"],serial_reused=b["reused"],defer_reused=d["reused"],
                open_met=a["planned_met"],serial_met=b["planned_met"],
                defer_met=d["planned_met"],
                held_ms=b["held_ms"],
                saved_defer_vs_open_ms=a["planned_ttft_ms"]-d["planned_ttft_ms"],
                saved_defer_vs_serial_ms=b["planned_ttft_ms"]-d["planned_ttft_ms"],
                defer_reason=d["defer_reason"],defer_ms=d["defer_ms"],
                overrun_ms=d["overrun_ms"],parent_hit=d["parent_hit"],
                remaining_ms=d["remaining_ms"],saving_ms=d["saving_ms"]))
    return rows,conditions,paired


def summarize(rows,defer_arm):
    arms=("open","serial",defer_arm)
    stats=[]
    for trial in (*TRIALS,"all"):
        chosen=TRIALS if trial=="all" else (trial,)
        for scope in ("followup","initial","all"):
            for arm in arms:
                g=[r for r in rows if r["trial"] in chosen and r["arm"]==arm
                   and (scope=="all" or r["turns"]==(5 if scope=="followup" else 3))]
                reasons=Counter(r["defer_reason"] for r in g if r["defer_reason"] in EXIT_REASONS)
                elapsed=0.
                for t in chosen:
                    tr=[r for r in g if r["trial"]==t]
                    if tr:
                        elapsed+=(max(r["planned_ms"]+r["planned_e2e_ms"] for r in tr)
                                  -min(r["planned_ms"] for r in tr))/1000
                met=sum(r["planned_met"] for r in g)
                def q(key,percent):
                    return quantile([r[key] for r in g],percent)
                stats.append(dict(
                    trial=trial,scope=scope,arm=arm,n=len(g),
                    hits=sum(r["reused"]>0 for r in g),
                    parent_hits=sum(r["parent_hit"] for r in g),
                    deferred=sum(reasons.values()),
                    timeout=reasons["timeout"],completed=reasons["completed"],
                    cancelled=reasons["cancelled"],
                    over_cap=sum(r["defer_reason"]=="over_cap" for r in g),
                    low_gain=sum(r["defer_reason"]=="low_gain" for r in g),
                    revised=reasons["revised"],
                    planned_ttft_p50_ms=q("planned_ttft_ms",50),
                    planned_ttft_p95_ms=q("planned_ttft_ms",95),
                    sent_ttft_p95_ms=q("ttft_ms",95),
                    tpot_p95_ms=q("tpot_ms",95),
                    planned_e2e_p95_ms=q("planned_e2e_ms",95),
                    planned_met=met,
                    planned_goodput_rps=met/elapsed if elapsed>0 else None,
                    mean_defer_ms=mean(r["defer_ms"] for r in g) if g else None,
                    max_overrun_ms=max(r["overrun_ms"] for r in g) if g else None,
                    mean_queue_ms=mean(r["queue_ms"] for r in g) if g else None,
                    mean_first_text_service_ms=mean(r["first_text_service_ms"] for r in g) if g else None,
                    prefill_tokens=sum(r["prefill_tokens"] for r in g),
                    reused_tokens=sum(r["reused"] for r in g)))
    return stats


def output_agreement(runs,defer_arm=None):
    """Count matching and differing output SHA256 hashes for paired runs.

    ``runs`` is an iterable of row dictionaries with ``trial``, ``arm``,
    ``index``, ``turns`` and ``output_sha256`` keys (as returned by
    :func:`read`).  Results are grouped by comparison and by scope
    (``all`` requests and ``followup`` requests only).
    """
    arms={}
    for row in runs:
        arm=row.get("arm")
        require(isinstance(arm,str) and arm,"invalid arm")
        require(is_sha256(row.get("output_sha256")),"invalid output hash")
        key=(row.get("trial"),row.get("index"))
        bucket=arms.setdefault(arm,{})
        require(key not in bucket,"duplicate output row")
        bucket[key]=row
    if defer_arm is None:
        deferred=sorted(a for a in arms if a.startswith("defer"))
        require(len(deferred)==1,"cannot infer defer arm")
        defer_arm=deferred[0]
    require(defer_arm in arms,"missing defer arm")
    result={}
    for label,left,right in (("defer_vs_open",defer_arm,"open"),
                             ("defer_vs_serial",defer_arm,"serial"),
                             ("open_vs_serial","open","serial")):
        require(left in arms and right in arms,f"missing arm for {label}")
        left_rows,right_rows=arms[left],arms[right]
        require(left_rows.keys()==right_rows.keys(),f"unpaired output rows: {label}")
        result[label]={}
        for scope in ("all","followup"):
            keys=[key for key in sorted(left_rows)
                  if scope=="all" or left_rows[key].get("turns")==5]
            for key in keys:
                require(left_rows[key].get("turns")==right_rows[key].get("turns"),
                        f"unpaired request turns: {label}")
            total=len(keys)
            same=sum(left_rows[key]["output_sha256"]==right_rows[key]["output_sha256"]
                     for key in keys)
            result[label][scope]=dict(total=total,same=same,different=total-same)
    return result


def rounded(row):
    return {k:round(v,3) if isinstance(v,float) else v for k,v in row.items()}


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(rounded,rows))


def readme(stats,paired,defer_ms,prefix_defer_v2=False,output_diff=None):
    arms=("open","serial",f"defer{defer_ms}")
    by_stat={(s["trial"],s["scope"],s["arm"]):s for s in stats}
    if prefix_defer_v2:
        intro=(f"三组分别为按计划发送（`open`）、等同一会话上一条收完再发（`serial`），"
               f"以及按计划发送并开启服务端 `TOKENFLOW_PREFIX_DEFER_MS={defer_ms}` 与 "
               f"`TOKENFLOW_PREFIX_DEFER_V2=1`（拥塞感知有界等待）的 `defer{defer_ms}`。")
    else:
        intro=(f"三组分别为按计划发送（`open`）、等同一会话上一条收完再发（`serial`），"
               f"以及按计划发送并开启服务端 `TOKENFLOW_PREFIX_DEFER_MS={defer_ms}`"
               f"（`defer{defer_ms}`）。")
    lines=["# 有界前缀等待三组配对报告","",
           "[逐条交互对照](index.html) · [配对数据](paired.csv) · "
           "[统计汇总](summary.csv) · [运行条件](conditions.csv)","",
           intro,"",
           "![三组追问首字 P95 与逐条 defer 提前量](prefix_defer.png)","",
           "## 1–4 轮追问首字 P95（从计划时刻计）","",
           f"|轮次|`open`|`serial`|`defer{defer_ms}`|","|---|---:|---:|---:|"]
    for trial in (*TRIALS,"all"):
        label="全部" if trial=="all" else f"第 {trial} 轮"
        values=[by_stat[(trial,"followup",arm)]["planned_ttft_p95_ms"] for arm in arms]
        lines.append(f"|{label}|"+"|".join(f"{v:.1f} ms" for v in values)+"|")
    lines.extend(["","## 全体达标数（计划时刻 500 ms 首字且 25 ms/token）","",
                  f"|轮次|`open`|`serial`|`defer{defer_ms}`|","|---|---:|---:|---:|"])
    for trial in (*TRIALS,"all"):
        label="全部" if trial=="all" else f"第 {trial} 轮"
        cells=[f'{by_stat[(trial,"all",arm)]["planned_met"]}/{by_stat[(trial,"all",arm)]["n"]}'
               for arm in arms]
        lines.append(f"|{label}|"+"|".join(cells)+"|")
    lines.extend(["","## 第 4 轮 index=35/34/21 三组拆解","",
                  "|index|session|turns|open 首字/reused/达标|serial 首字/reused/达标|"
                  f"defer 首字/reused/达标|defer 原因|defer_ms|overrun_ms|parent_hit|",
                  "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"])
    by_pair={(p["trial"],p["index"]):p for p in paired}
    for index in (35,34,21):
        p=by_pair.get((4,index))
        require(p is not None,f"missing trial 4 index {index}")
        def cell(prefix):
            return (f'{p[prefix+"_planned_ttft_ms"]:.1f} / {p[prefix+"_reused"]} / '
                    f'{p[prefix+"_met"]}')
        lines.append(
            f"|{index}|{p['session']}|{p['turns']}|{cell('open')}|{cell('serial')}|{cell('defer')}"
            f"|{p['defer_reason']}|{p['defer_ms']:.1f}|{p['overrun_ms']:.1f}|{p['parent_hit']}|")
    follow=[p for p in paired if p["turns"]==5]
    worst_by_arm={}
    for label,key,shown in (("open","open_planned_ttft_ms","open"),
                            ("serial","serial_planned_ttft_ms","serial")):
        worst=max(follow,key=lambda p:p["defer_planned_ttft_ms"]-p[key])
        delta=worst["defer_planned_ttft_ms"]-worst[key]
        worst_by_arm[shown]=(worst,key,delta)
    degraded=any(delta>1e-9 for _,_,delta in worst_by_arm.values())
    heading=("## 反例：defer 慢于对照的最差追问" if degraded
             else "## defer 与对照的最差追问（无正退化）")
    lines.extend(["",heading,""])
    for shown,(worst,key,delta) in worst_by_arm.items():
        if delta>1e-9:
            lines.append(
                f"- defer 慢于 {shown}：第 {worst['trial']} 轮 index={worst['index']}，"
                f"session={worst['session']}，{worst['defer_planned_ttft_ms']:.1f} ms "
                f"对 {worst[key]:.1f} ms，慢 {delta:.1f} ms。")
        elif delta<-1e-9:
            lines.append(
                f"- defer 快于 {shown}：第 {worst['trial']} 轮 index={worst['index']}，"
                f"session={worst['session']}，{worst['defer_planned_ttft_ms']:.1f} ms "
                f"对 {worst[key]:.1f} ms，快 {abs(delta):.1f} ms。")
        else:
            lines.append(
                f"- defer 与 {shown} 持平：第 {worst['trial']} 轮 index={worst['index']}，"
                f"session={worst['session']}，{worst['defer_planned_ttft_ms']:.1f} ms "
                f"对 {worst[key]:.1f} ms，最差差值 0.0 ms。")
    if prefix_defer_v2:
        worst=max(follow,key=lambda p:max(
            p["defer_planned_ttft_ms"]-p["open_planned_ttft_ms"],
            p["defer_planned_ttft_ms"]-p["serial_planned_ttft_ms"]))
        slow_open=worst["defer_planned_ttft_ms"]-worst["open_planned_ttft_ms"]
        slow_serial=worst["defer_planned_ttft_ms"]-worst["serial_planned_ttft_ms"]
        n=by_stat[("all","all",arms[2])]["n"]
        serial_met=by_stat[("all","all","serial")]["planned_met"]
        defer_met=by_stat[("all","all",arms[2])]["planned_met"]
        def direction(arm,delta):
            if delta>1e-9:
                return f"慢于 `{arm}` {delta:.1f} ms"
            if delta<-1e-9:
                return f"快于 `{arm}` {abs(delta):.1f} ms"
            return f"持平 `{arm}`"
        if slow_open>1e-9 or slow_serial>1e-9:
            lead="拥塞感知有界等待扩大了可等待的窗口，但并不总是更快："
        else:
            lead="拥塞感知有界等待扩大了可等待的窗口，本次配对中最差追问快于或持平对照："
        compare=(f"第 {worst['trial']} 轮 `index={worst['index']}` "
                 f"{direction('open',slow_open)}、{direction('serial',slow_serial)}。")
        if serial_met>defer_met:
            met_text=(f"全体 {n} 条达标数中，`serial` 为 {serial_met}/{n}，仍略高于 "
                      f"`defer{defer_ms}-v2` 的 {defer_met}/{n}。")
        elif serial_met==defer_met:
            met_text=(f"全体 {n} 条达标数中，`serial` 与 `defer{defer_ms}-v2` 持平，"
                      f"均为 {serial_met}/{n}。")
        else:
            met_text=(f"全体 {n} 条达标数中，`defer{defer_ms}-v2` 为 {defer_met}/{n}，"
                      f"高于 `serial` 的 {serial_met}/{n}。")
        lines.extend(["",lead+compare+met_text])
    lines.extend(["","`planned_ttft_ms = lag_ms + ttft_ms`，含等待与发送偏移；"
                  "`planned_met` 要求从计划时刻起首字不超过 500 ms 且每 token 时间不超过 25 ms。"
                  "逐条数值见 `paired.csv`，运行条件与完整 defer 计数器见 `conditions.csv`。",""])
    if output_diff is not None:
        lines.extend(["## 输出摘要一致率（`output_sha256`）","",
                      "|对照|一致（全部）|差异（全部）|一致（仅追问）|差异（仅追问）|",
                      "|---|---:|---:|---:|---:|"])
        for key,label in (("defer_vs_open",f"`{arms[2]}` vs `open`"),
                          ("defer_vs_serial",f"`{arms[2]}` vs `serial`"),
                          ("open_vs_serial","`open` vs `serial`")):
            every=output_diff[key]["all"]
            followup=output_diff[key]["followup"]
            lines.append(f"|{label}|{every['same']}/{every['total']}|"
                         f"{every['different']}/{every['total']}|"
                         f"{followup['same']}/{followup['total']}|"
                         f"{followup['different']}/{followup['total']}|")
        lines.extend(["","输出摘要一致表示生成文本逐字节相同；差异反映采样或调度时序不同。",""])
    if prefix_defer_v2:
        lines.extend(["## 复算和绘图","",
            "离线复算只需 Python 3.11+ 标准库；绘图另需 "
            "[Matplotlib](../../tools/requirements-plot.txt) 和中文字体。","",
            "~~~bash",
            f"python3 tools/prefix_defer_report.py results/defer build/prefix-defer-check --defer-ms {defer_ms}",
            f"python3 tools/plot_prefix_defer.py results/defer build/prefix-defer-check --defer-ms {defer_ms} --pdf",
            "~~~","",
            "按[运行说明](../../docs/usage.md)准备模型和服务后，可用 "
            f"`python3 tools/width_load.py build/new-defer --prefix-defer-ms {defer_ms} --prefix-defer-v2` "
            "按同一到达计划重新采集：","",
            "~~~bash",
            f"python3 tools/width_load.py build/new-defer --prefix-defer-ms {defer_ms} --prefix-defer-v2",
            f"python3 tools/prefix_defer_report.py build/new-defer build/new-defer-report --defer-ms {defer_ms} --verify-data",
            "~~~",""])
    return "\n".join(lines)


def page_data(rows,paired,defer_ms):
    arms=("open","serial",f"defer{defer_ms}")
    by_key={(r["trial"],r["arm"],r["index"]):r for r in rows}
    requests=[]
    for pair in paired:
        record={k:pair[k] for k in ("trial","index","session","turns","group","planned_ms","prompt")}
        for arm in arms:
            row=by_key[(pair["trial"],arm,pair["index"])]
            record[arm]=dict(
                planned_ttft_ms=round(row["planned_ttft_ms"],3),
                tpot_ms=round(row["tpot_ms"],3),
                reused=row["reused"],
                held_ms=round(row["held_ms"],3),
                defer_reason=row["defer_reason"],
                defer_ms=round(row["defer_ms"],3),
                overrun_ms=round(row["overrun_ms"],3),
                parent_hit=row["parent_hit"],
                remaining_ms=None if row["remaining_ms"] is None else round(row["remaining_ms"],3),
                saving_ms=None if row["saving_ms"] is None else round(row["saving_ms"],3))
        requests.append(record)
    return dict(defer_ms=defer_ms,defer_arm=f"defer{defer_ms}",arms=list(arms),
                targets=dict(ttft_ms=TARGET_TTFT,tpot_ms=TARGET_TPOT),requests=requests)


def render_page(rows,paired,defer_ms,out):
    template=Path(__file__).with_name("prefix_defer.html").read_text(encoding="utf8")
    payload=page_data(rows,paired,defer_ms)
    page=template.replace("/*DATA*/",json.dumps(payload,ensure_ascii=False,
                                                allow_nan=False,separators=(",",":")))
    (out/"index.html").write_text(page,encoding="utf8",newline="\n")


def render(data,out,*,defer_ms=None,include_output_diff=False):
    rows,conditions,paired=data
    if defer_ms is None:
        arms=sorted({r["arm"] for r in rows})
        deferred=[a for a in arms if a.startswith("defer")]
        require(len(deferred)==1,"cannot infer defer arm")
        defer_ms=int(deferred[0][5:])
    defer_arm=f"defer{defer_ms}"
    stats=summarize(rows,defer_arm)
    prefix_defer_v2=bool(rows and rows[0].get("prefix_defer_v2"))
    output_diff=output_agreement(rows,defer_arm) if include_output_diff else None
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"summary.csv",stats)
    write_csv(out/"paired.csv",paired)
    write_csv(out/"conditions.csv",conditions)
    (out/"README.md").write_text(readme(stats,paired,defer_ms,prefix_defer_v2,output_diff),
                                  encoding="utf8",newline="\n")
    render_page(rows,paired,defer_ms,out)
    return stats


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--defer-ms",type=int,default=300)
    cli.add_argument("--verify-data",action="store_true",
                     help="verify source IDs and tokenization with local OASST1/tokenizer")
    cli.add_argument("--include-output-diff",action="store_true",
                     help="include output_sha256 agreement statistics in README")
    args=cli.parse_args()
    try:
        data=read(args.source,defer_ms=args.defer_ms,verify_data=args.verify_data)
        stats=render(data,args.output,defer_ms=args.defer_ms,
                     include_output_diff=args.include_output_diff)
    except ValueError as error:
        cli.exit(1,f"prefix_defer_report: {error}\n")
    for arm in ("open","serial",f"defer{args.defer_ms}"):
        row=next(r for r in stats if r["trial"]=="all" and r["scope"]=="followup" and r["arm"]==arm)
        print(f"{arm} follow-up: planned TTFT P95 {row['planned_ttft_p95_ms']:.1f} ms, "
              f"met {row['planned_met']}/{row['n']}")
