"""Compare A0 (cache off), A1 (prompt-only) and A2 (prompt + generated KV).

Two benchmark families are run:
1. fixed-history replay: A0 first generates all multi-turn answers, then each arm
   replays exactly the same histories turn by turn.
2. closed-loop multi-turn: each arm continues from its own previous answer, plus
   an extra eviction-pressure counterexample with slots=2, a small prefix budget
   and round-robin session rotation.

No prompt or model reply text is exported; only statistics, lengths, reused-token
counts, client TTFT, SHA256 digests, divergence positions and counters are saved.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import time

from compare import instance,metrics,PORT
from serving import device

CHUNK_TOKENS=64
TURNS=3
TAG="prefix-generated-bench-v1"
ARMS=("A0","A1","A2")
ARM_CONFIG={
    "A0":dict(cache=False,generated=False,label="cache off"),
    "A1":dict(cache=True,generated=False,label="prompt-only cache"),
    "A2":dict(cache=True,generated=True,label="prompt + generated KV"),
}
PRESSURE_SESSIONS=4
PRESSURE_SLOTS=2
PRESSURE_PREFIX_SLOTS=4
PRESSURE_PREFIX_CAP=1024


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def wait_idle(timeout=30):
    deadline=time.monotonic()+timeout
    state=None
    while time.monotonic()<deadline:
        state=metrics()
        if not any(state[k] for k in
                   ("active","queued","outstanding","positions","reserved",
                    "pending_frames","pending_bytes","prefix_defer_active")):
            require(state["outstanding"]==state["active"]==state["reserved"]==0,
                    "server did not become idle")
            return state
        time.sleep(.005)
    raise RuntimeError(f"server did not become idle: {state}")


def chat(messages,max_tokens,cache_key=None):
    """Return (record, text); text stays in memory and is never serialized."""
    body={"stream":True,"messages":messages,"max_tokens":max_tokens}
    if cache_key is not None:
        body["prompt_cache_key"]=cache_key
    payload=json.dumps(body,ensure_ascii=False).encode()
    conn=http.client.HTTPConnection("127.0.0.1",PORT,timeout=120)
    sent=time.monotonic()
    record={"ok":False}
    parts=[]
    digest=hashlib.sha256()
    first=None
    try:
        conn.request("POST","/v1/chat/completions",payload,
                     {"Content-Type":"application/json"})
        response=conn.getresponse()
        record["status"]=response.status
        if response.status!=200:
            detail=response.read(4096)
            try:
                record["error"]=json.loads(detail).get("error","http error")
            except ValueError:
                record["error"]="http error"
            return record,""
        for line in response:
            if line.strip()==b"data: [DONE]":
                record["ok"]=first is not None and "tokens" in record
                break
            if not line.startswith(b"data: "):
                continue
            chunk=json.loads(line[6:])
            if "error" in chunk:
                record["error"]=str(chunk["error"])
                break
            choice=chunk["choices"][0]
            content=choice["delta"]["content"]
            if content:
                now=time.monotonic()
                if first is None:
                    first=now
                    record["ttft_ms"]=(first-sent)*1000
                parts.append(content)
                digest.update(content.encode())
            if "tokenflow" in chunk:
                record.update(chunk["tokenflow"])
                record["finish"]=choice["finish_reason"]
        else:
            record["error"]="incomplete response"
    except (OSError,http.client.HTTPException,ValueError) as error:
        record["error"]=type(error).__name__
    finally:
        record["e2e_ms"]=(time.monotonic()-sent)*1000
        conn.close()
    text="".join(parts)
    record["output_sha256"]=digest.hexdigest()
    record["output_chars"]=len(text)
    return record,text


def messages_sha256(messages):
    payload=json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def first_difference(left,right):
    for index,(a,b) in enumerate(zip(left,right)):
        if a!=b:
            return index
    return min(len(left),len(right)) if len(left)!=len(right) else None


def file_sha(path):
    try:
        with Path(path).open("rb") as source:
            return hashlib.file_digest(source,"sha256").hexdigest()
    except OSError:
        return None


def parse_record(record,arm,cache_key_expected):
    if record.get("ok") is not True:
        raise RuntimeError(
            f"{arm}: request failed status={record.get('status')} "
            f"error={record.get('error')}")
    require(record.get("status")==200,f"{arm}: HTTP status changed")
    require(record.get("finish") in ("stop","length"),f"{arm}: invalid finish reason")
    prompt=record.get("prompt")
    tokens=record.get("tokens")
    require(type(prompt) is int and prompt>0,f"{arm}: invalid prompt length")
    require(type(tokens) is int and tokens>=1,f"{arm}: invalid output length")
    fed=tokens-int(record["finish"]=="length")
    require(fed>=0,f"{arm}: negative committed answer tokens")
    # Protocol rule: committed_answer_tokens counts answer tokens actually fed
    # to the model, i.e. pos - prompt, and never the last sampled token on length.
    if arm=="A2":
        require("committed_answer_tokens" in record,
                f"{arm}: missing committed_answer_tokens")
        committed=record["committed_answer_tokens"]
        require(type(committed) is int and committed==fed,
                f"{arm}: committed_answer_tokens != model-fed answer tokens")
        if "pos" in record:
            require(type(record["pos"]) is int
                    and record["pos"]==prompt+committed,
                    f"{arm}: committed_answer_tokens != pos - prompt")
    else:
        committed=record.get("committed_answer_tokens")
        if committed is not None:
            require(type(committed) is int and committed in (0,fed),
                    f"{arm}: invalid committed_answer_tokens")
            if committed and "pos" in record:
                require(record["pos"]==prompt+committed,
                        f"{arm}: committed_answer_tokens != pos - prompt")
        if "pos" in record:
            require(type(record["pos"]) is int and record["pos"]==prompt+fed,
                    f"{arm}: pos != prompt + model-fed answer tokens")
    reused=record.get("reused_prompt_tokens",0)
    if cache_key_expected:
        require("reused_prompt_tokens" in record,
                f"{arm}: missing reused_prompt_tokens")
    require(type(reused) is int and 0<=reused<prompt,
            f"{arm}: invalid reused_prompt_tokens")
    if not cache_key_expected:
        require(reused==0,f"{arm}: cache-off request reused prefix KV")
    timing=record.get("timing_v1")
    prefill=prompt-reused
    if isinstance(timing,dict):
        require(timing.get("prefill_tokens")==prefill,
                f"{arm}: prefill_tokens != prompt - reused")
        require(timing.get("decode_tokens")==fed,
                f"{arm}: decode_tokens != committed answer tokens")
    ttft=record.get("ttft_ms")
    require(isinstance(ttft,(int,float)) and math.isfinite(ttft) and ttft>=0,
            f"{arm}: missing or invalid client TTFT")
    e2e=record.get("e2e_ms")
    require(isinstance(e2e,(int,float)) and math.isfinite(e2e) and e2e>0,
            f"{arm}: invalid client duration")
    return dict(prompt=prompt,reused=reused,prefill=prefill,fed=fed,
                committed=committed,tokens=tokens,finish=record["finish"],
                ttft_ms=ttft,e2e_ms=e2e)


def build_sample(*,bench,arm,session,turn,record,before,after,messages):
    cache_on=arm!="A0"
    parsed=parse_record(record,arm,cache_on)
    require(after.get("prefix_generated") is (arm=="A2"),
            f"{arm}: metrics prefix_generated mismatch")
    require(after["prefix_fallbacks"]==0,f"{arm}: prefix_fallbacks != 0")
    require(after["idle_prefix_tokens"]<=after["prefix_limit"],
            f"{arm}: idle_prefix_tokens exceeds prefix_limit")
    lookups=after["prefix_lookups"]-before["prefix_lookups"]
    hits=after["prefix_hits"]-before["prefix_hits"]
    evictions=after["prefix_evictions"]-before["prefix_evictions"]
    reused_delta=after["reused_prompt_tokens"]-before["reused_prompt_tokens"]
    if cache_on:
        require(lookups==1,f"{arm}: lookup counter did not advance by one")
        require(hits==int(parsed["reused"]>0),f"{arm}: hit counter mismatch")
        require(reused_delta==parsed["reused"],
                f"{arm}: metric reused counter mismatch")
    else:
        require(lookups==0 and hits==0 and reused_delta==0,
                f"{arm}: cache-off counters changed")
        require(after["idle_prefix_tokens"]==0,
                f"{arm}: cache off retained idle prefix KV")
    return dict(
        bench=bench,arm=arm,session=session,turn=turn,
        prompt=parsed["prompt"],
        reused_prompt_tokens=parsed["reused"],
        prefill_tokens=parsed["prefill"],
        ttft_ms=round(parsed["ttft_ms"],3),
        e2e_ms=round(parsed["e2e_ms"],3),
        wait_ms=round(float(record.get("wait_ms",0.0)),3),
        service_ms=round(float(record.get("service_ms",0.0)),3),
        output_tokens=parsed["tokens"],
        finish=parsed["finish"],
        output_sha256=record["output_sha256"],
        output_chars=record.get("output_chars",0),
        committed_answer_tokens=parsed["committed"],
        pos=record.get("pos"),
        history_sha256=messages_sha256(messages),
        prefix_hits_delta=hits,
        prefix_lookups_delta=lookups,
        prefix_evictions_delta=evictions,
        idle_prefix_tokens=after["idle_prefix_tokens"],
        prefix_fallbacks_total=after["prefix_fallbacks"],
        prefix_generated=after["prefix_generated"],
    )


def build_main_sessions(count):
    sessions=[]
    for index in range(count):
        filler=" x"*(180+18*(index%5))
        mode=index%4
        if mode==0:
            users=[
                filler+"\n请从 1 数到 300，用英文逗号分隔，只输出数字列表，不要解释。",
                "请继续上面的列表，从 301 数到 500，用英文逗号分隔，只输出数字。",
                "请把上一个列表的最后 20 个数字倒序写出，用英文逗号分隔，只输出数字。",
            ]
        elif mode==1:
            users=[
                filler+"\nList the integers from 1 to 300 in order, separated by "
                         "commas. Output only the list.",
                "Continue the list from 301 to 500 in order, separated by commas. "
                "Output only the numbers.",
                "Write the last 20 numbers from the previous list in reverse order, "
                "separated by commas. Output only the numbers.",
            ]
        elif mode==2:
            users=[
                filler+"\n请写一个完整的 Python 脚本，包含三个带类型注解和文档字符串的函数："
                         "`sum_squares(n)`、`sum_cubes(n)` 和 `main()`；`main()` 打印 "
                         "n=1..20 的表格。把完整脚本放在一个 ```python 代码块中，不要输出其他内容。",
                "请在上面的脚本中新增带类型注解和文档字符串的函数 `fourth_sum(n)`，"
                "只返回更新后的完整 ```python 代码块，保持已有函数不变。",
                "请逐行列出最终脚本里的函数名和各自作用，只输出列表，不要输出代码。",
            ]
        else:
            users=[
                filler+"\nWrite a complete Python script with three functions: "
                         "`sum_squares(n)`, `sum_cubes(n)`, and `main()`. Each function "
                         "needs type hints and a docstring. `main()` prints a table for "
                         "n=1..20. Put the entire script in one ```python code block and "
                         "output nothing else.",
                "Add a function `fourth_sum(n)` with a docstring and type hint to the "
                "script above. Return only the full updated ```python code block and "
                "keep the existing functions unchanged.",
                "List the function names in the final script and one sentence for each "
                "docstring, one per line. Output only the list.",
            ]
        sessions.append({"users":users})
    return sessions


def build_pressure_sessions():
    sessions=[]
    for index in range(PRESSURE_SESSIONS):
        filler=" p"*(158+4*(index%3))
        users=[
            filler+f"\nSession {index+1}: list the integers from 1 to 200 in order "
                   "separated by commas. Output only the numbers.",
            "Continue the list with the next 200 integers in order, separated by "
            "commas. Output only the numbers.",
            "Write the last 20 numbers from the previous list in reverse order, "
            "separated by commas. Output only the numbers.",
        ]
        sessions.append({"users":users})
    return sessions


def fixed_messages(session,turn_index):
    messages=[]
    for index in range(turn_index+1):
        messages.append({"role":"user","content":session["users"][index]})
        if index<turn_index:
            messages.append({"role":"assistant","content":session["answers"][index]})
    return messages


def server_config_checks(state,*,arm,slots,prefix_tokens,prefix_slots=None):
    require(state["slots"]==slots,f"{arm}: wrong slot count")
    require(state["prefix_limit"]==prefix_tokens,f"{arm}: wrong prefix_limit")
    require(state["chunk_tokens"]==CHUNK_TOKENS,f"{arm}: wrong chunk_tokens")
    require(state["prefix_fallbacks"]==0,f"{arm}: prefix_fallbacks != 0")
    require(state.get("prefix_generated") is (arm=="A2"),
            f"{arm}: metrics prefix_generated mismatch")
    if prefix_tokens:
        require(state["prefix_alignment"]==CHUNK_TOKENS,
                f"{arm}: prefix alignment mismatch")
        if prefix_slots is not None:
            require(state["prefix_slots"]==prefix_slots,
                    f"{arm}: wrong prefix_slots")
    else:
        require(state["idle_prefix_tokens"]==0,f"{arm}: cache off is not empty")


def generate_histories(sessions,*,slots,max_tokens,tag):
    history=[]
    rows=[]
    with instance("fcfs",slots=slots,prefix_tokens=0,prefix_generated=False,
                  request_timing=True):
        state=wait_idle()
        server_config_checks(state,arm="A0",slots=slots,prefix_tokens=0)
        for session_index,session in enumerate(sessions):
            messages=[]
            answers=[]
            for turn,user in enumerate(session["users"],1):
                messages.append({"role":"user","content":user})
                before=wait_idle()
                record,text=chat(messages,max_tokens,None)
                after=wait_idle()
                row=build_sample(bench=tag,arm="A0",session=session_index,
                                 turn=turn,record=record,before=before,after=after,
                                 messages=messages)
                rows.append(row)
                answers.append(text)
                messages.append({"role":"assistant","content":text})
            history.append({"users":list(session["users"]),"answers":answers})
        final=wait_idle()
        require(final["prefix_fallbacks"]==0,"A0 generation prefix_fallbacks != 0")
    return history,rows


def replay_fixed(history,*,args,slots,prefix_tokens,tag,pressure=False):
    if pressure:
        order=[(session,turn) for turn in range(TURNS)
               for session in range(len(history))]
    else:
        order=[(session,turn) for session in range(len(history))
               for turn in range(TURNS)]
    all_rows=[]
    reference_rows={}
    reference_texts={}
    for arm in ARMS:
        cache_on=arm!="A0"
        limit=0 if arm=="A0" else prefix_tokens
        pslots=PRESSURE_PREFIX_SLOTS if pressure and cache_on else None
        rows=[]
        texts={}
        with instance("fcfs",slots=slots,prefix_tokens=limit,
                      prefix_generated=(arm=="A2"),request_timing=True,
                      prefix_slots=pslots):
            state=wait_idle()
            server_config_checks(state,arm=arm,slots=slots,
                                 prefix_tokens=limit,prefix_slots=pslots)
            for session,turn in order:
                messages=fixed_messages(history[session],turn)
                key=f"{tag}-{session}" if cache_on else None
                before=wait_idle()
                record,text=chat(messages,args.max_tokens,key)
                after=wait_idle()
                row=build_sample(bench=tag,arm=arm,session=session,turn=turn+1,
                                 record=record,before=before,after=after,
                                 messages=messages)
                rows.append(row)
                texts[(session,turn)]=text
            final=wait_idle()
            require(final["prefix_fallbacks"]==0,f"{arm}: prefix_fallbacks != 0")
            print(f"{tag} fixed {arm}: reuse={sum(r['reused_prompt_tokens'] for r in rows)} "
                  f"evictions={sum(r['prefix_evictions_delta'] for r in rows)}",
                  flush=True)
        if arm=="A0":
            reference_rows={(r["session"],r["turn"]):r for r in rows}
            reference_texts=texts
        for row in rows:
            key=(row["session"],row["turn"]-1)
            reference=reference_rows[(row["session"],row["turn"])]
            row["history_matches_a0"]=row["history_sha256"]==reference["history_sha256"]
            same=row["output_sha256"]==reference["output_sha256"]
            row["matches_a0"]=same
            row["a0_output_sha256"]=reference["output_sha256"]
            row["first_diff_char"]=None
            if not same and arm!="A0":
                row["first_diff_char"]=first_difference(
                    texts[key],reference_texts[key])
        all_rows.extend(rows)
    return all_rows


def replay_closed_loop(sessions,*,args,slots,prefix_tokens,tag):
    all_rows=[]
    reference_rows={}
    reference_texts={}
    for arm in ARMS:
        cache_on=arm!="A0"
        limit=0 if arm=="A0" else prefix_tokens
        rows=[]
        texts={}
        with instance("fcfs",slots=slots,prefix_tokens=limit,
                      prefix_generated=(arm=="A2"),request_timing=True):
            state=wait_idle()
            server_config_checks(state,arm=arm,slots=slots,prefix_tokens=limit)
            for session_index,session in enumerate(sessions):
                messages=[]
                for turn,user in enumerate(session["users"],1):
                    messages.append({"role":"user","content":user})
                    key=f"{tag}-{session_index}" if cache_on else None
                    before=wait_idle()
                    record,text=chat(messages,args.max_tokens,key)
                    after=wait_idle()
                    row=build_sample(bench=tag,arm=arm,session=session_index,
                                     turn=turn,record=record,before=before,
                                     after=after,messages=messages)
                    rows.append(row)
                    texts[(session_index,turn-1)]=text
                    messages.append({"role":"assistant","content":text})
            final=wait_idle()
            require(final["prefix_fallbacks"]==0,f"{arm}: prefix_fallbacks != 0")
            print(f"{tag} closed {arm}: reuse={sum(r['reused_prompt_tokens'] for r in rows)} "
                  f"evictions={sum(r['prefix_evictions_delta'] for r in rows)}",
                  flush=True)
        if arm=="A0":
            reference_rows={(r["session"],r["turn"]):r for r in rows}
            reference_texts=texts
        for row in rows:
            key=(row["session"],row["turn"]-1)
            reference=reference_rows[(row["session"],row["turn"])]
            row["history_matches_a0"]=row["history_sha256"]==reference["history_sha256"]
            same=row["output_sha256"]==reference["output_sha256"]
            row["matches_a0"]=same
            row["a0_output_sha256"]=reference["output_sha256"]
            row["first_diff_char"]=None
            if not same and arm!="A0":
                row["first_diff_char"]=first_difference(
                    texts[key],reference_texts[key])
        all_rows.extend(rows)
    return all_rows


def quantile(values,percent):
    if not values:
        return None
    ordered=sorted(values)
    return ordered[max(1,math.ceil(len(ordered)*percent/100))-1]


def stats_block(rows):
    if not rows:
        return {"requests":0}
    reused=[r["reused_prompt_tokens"] for r in rows]
    prefill=[r["prefill_tokens"] for r in rows]
    ttft=[r["ttft_ms"] for r in rows]
    e2e=[r["e2e_ms"] for r in rows]
    block=dict(
        requests=len(rows),
        reused_prompt_tokens_total=sum(reused),
        reused_prompt_tokens_mean=round(sum(reused)/len(rows),3),
        prefill_tokens_total=sum(prefill),
        prefill_tokens_mean=round(sum(prefill)/len(rows),3),
        ttft_ms_mean=round(sum(ttft)/len(rows),3),
        ttft_ms_median=round(quantile(ttft,50),3),
        ttft_ms_p95=round(quantile(ttft,95),3),
        e2e_ms_mean=round(sum(e2e)/len(rows),3),
        output_tokens_total=sum(r["output_tokens"] for r in rows),
        output_tokens_mean=round(sum(r["output_tokens"] for r in rows)/len(rows),3),
        prefix_evictions_total=sum(r["prefix_evictions_delta"] for r in rows),
        prefix_fallbacks_total=max(r["prefix_fallbacks_total"] for r in rows),
        idle_prefix_tokens_max=max(r["idle_prefix_tokens"] for r in rows),
        committed_answer_tokens_total=sum(
            r["committed_answer_tokens"] or 0 for r in rows),
    )
    if "matches_a0" in rows[0]:
        matches=sum(bool(r["matches_a0"]) for r in rows)
        block.update(
            hash_matches_a0=matches,
            hash_match_rate_a0=round(matches/len(rows),4),
            divergences_a0=len(rows)-matches,
            first_diff_char_max=max(
                (r["first_diff_char"] for r in rows
                 if r.get("first_diff_char") is not None),default=None),
            history_matches_a0=sum(bool(r.get("history_matches_a0")) for r in rows),
            history_match_rate_a0=round(
                sum(bool(r.get("history_matches_a0")) for r in rows)/len(rows),4),
        )
    return block


def summarize_group(rows):
    summary={
        "by_arm":{arm:stats_block([r for r in rows if r["arm"]==arm])
                  for arm in ARMS},
        "by_arm_turn":{
            arm:{str(turn):stats_block(
                [r for r in rows if r["arm"]==arm and r["turn"]==turn])
                for turn in range(1,TURNS+1)}
            for arm in ARMS},
        "deltas_a2_minus_a1":{},
    }
    for turn in range(1,TURNS+1):
        a1=summary["by_arm_turn"]["A1"][str(turn)]
        a2=summary["by_arm_turn"]["A2"][str(turn)]
        summary["deltas_a2_minus_a1"][str(turn)]={
            "reused_total":a2.get("reused_prompt_tokens_total",0)
                           -a1.get("reused_prompt_tokens_total",0),
            "reused_mean":round(a2.get("reused_prompt_tokens_mean",0)
                                -a1.get("reused_prompt_tokens_mean",0),3),
            "prefill_total":a2.get("prefill_tokens_total",0)
                            -a1.get("prefill_tokens_total",0),
            "prefill_mean":round(a2.get("prefill_tokens_mean",0)
                                 -a1.get("prefill_tokens_mean",0),3),
            "ttft_mean_ms":round(a2.get("ttft_ms_mean",0)
                                 -a1.get("ttft_ms_mean",0),3),
            "ttft_p95_ms":round(a2.get("ttft_ms_p95",0)
                                -a1.get("ttft_ms_p95",0),3),
        }
    a1=summary["by_arm"]["A1"]
    a2=summary["by_arm"]["A2"]
    summary["deltas_a2_minus_a1"]["all"]={
        "reused_total":a2["reused_prompt_tokens_total"]
                       -a1["reused_prompt_tokens_total"],
        "reused_mean":round(a2["reused_prompt_tokens_mean"]
                            -a1["reused_prompt_tokens_mean"],3),
        "prefill_total":a2["prefill_tokens_total"]-a1["prefill_tokens_total"],
        "prefill_mean":round(a2["prefill_tokens_mean"]
                             -a1["prefill_tokens_mean"],3),
        "ttft_mean_ms":round(a2["ttft_ms_mean"]-a1["ttft_ms_mean"],3),
        "ttft_p95_ms":round(a2["ttft_ms_p95"]-a1["ttft_ms_p95"],3),
    }
    return summary


def pressure_comparison(summary):
    a1=summary["by_arm"]["A1"]
    a2=summary["by_arm"]["A2"]
    reuse_delta=a2["reused_prompt_tokens_total"]-a1["reused_prompt_tokens_total"]
    ttft_delta=round(a2["ttft_ms_mean"]-a1["ttft_ms_mean"],3)
    eviction_delta=a2["prefix_evictions_total"]-a1["prefix_evictions_total"]
    return dict(
        reused_total_a1=a1["reused_prompt_tokens_total"],
        reused_total_a2=a2["reused_prompt_tokens_total"],
        reused_total_delta_a2_minus_a1=reuse_delta,
        ttft_mean_ms_a1=a1["ttft_ms_mean"],
        ttft_mean_ms_a2=a2["ttft_ms_mean"],
        ttft_mean_ms_delta_a2_minus_a1=ttft_delta,
        evictions_a1=a1["prefix_evictions_total"],
        evictions_a2=a2["prefix_evictions_total"],
        evictions_delta_a2_minus_a1=eviction_delta,
        reuse_regressed=reuse_delta<0,
        ttft_mean_increased=ttft_delta>0,
        evictions_increased=eviction_delta>0,
    )


def generate_summary(rows):
    return {
        "samples":rows,
        "summary":stats_block(rows),
        "sha256s":[[r["output_sha256"] for r in rows if r["session"]==session]
                   for session in range(max(r["session"] for r in rows)+1)],
    }


def fmt(value,spec=".2f"):
    return "n/a" if value is None else format(value,spec)


def consistency_lines(rows,limit=12):
    divergent=[r for r in rows if r.get("matches_a0") is False]
    if not divergent:
        return ["- 无分叉 / none"]
    lines=[]
    for row in divergent[:limit]:
        lines.append(
            f"- {row['arm']} session={row['session']} turn={row['turn']} "
            f"first_diff_char={row['first_diff_char']} "
            f"sha_a0={row.get('a0_output_sha256','')[:16]}... "
            f"sha_arm={row['output_sha256'][:16]}...")
    if len(divergent)>limit:
        lines.append(f"- ... 共 {len(divergent)} 条分叉，完整哈希见 summary.json / "
                     f"{len(divergent)} divergences, full hashes in summary.json")
    return lines


def arm_table(summary):
    lines=[
        "|组 Arm|轮 Turn|n|复用均值 mean reused|预填充均值 mean prefill|"
        "首字均值 mean TTFT ms|首字 P95 P95 TTFT ms|与 A0 一致率 vs A0|"
        "历史一致率 history vs A0|分叉数 divergences|淘汰 evictions|回退 fallbacks|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names={"A0":"A0 off","A1":"A1 prompt_only","A2":"A2 prompt_plus_gen"}
    for arm in ARMS:
        for turn in range(1,TURNS+1):
            block=summary["by_arm_turn"][arm][str(turn)]
            lines.append(
                f"|{names[arm]}|{turn}|{block['requests']}|"
                f"{fmt(block['reused_prompt_tokens_mean'])}|"
                f"{fmt(block['prefill_tokens_mean'])}|"
                f"{fmt(block['ttft_ms_mean'])}|{fmt(block['ttft_ms_p95'])}|"
                f"{fmt(100*block.get('hash_match_rate_a0',0),'.1f')}%|"
                f"{fmt(100*block.get('history_match_rate_a0',0),'.1f')}%|"
                f"{block.get('divergences_a0',0)}|"
                f"{block['prefix_evictions_total']}|"
                f"{block['prefix_fallbacks_total']}|")
    return lines


def delta_table(summary):
    lines=[
        "|轮 Turn|复用总增量 Δreused total|复用均值增量 Δreused mean|"
        "预填充均值增量 Δprefill mean|首字均值增量 ΔTTFT mean ms|"
        "首字 P95 增量 ΔTTFT P95 ms|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for turn in (*range(1,TURNS+1),"all"):
        d=summary["deltas_a2_minus_a1"][str(turn)]
        lines.append(
            f"|{turn}|{d['reused_total']}|{fmt(d['reused_mean'])}|"
            f"{fmt(d['prefill_mean'])}|{fmt(d['ttft_mean_ms'])}|"
            f"{fmt(d['ttft_p95_ms'])}|")
    return lines


def render_report(summary):
    config=summary["config"]
    fixed=summary["fixed_history"]
    closed=summary["closed_loop"]
    pressure=summary["eviction_pressure"]
    lines=[
        "# TOKENFLOW_PREFIX_GENERATED 三组对比报告 / A0 A1 A2 Benchmark Report",
        "",
        f"生成时间 / Generated: {summary['generated_at']}",
        "",
        "本报告只包含统计、长度、复用增量、客户端首字 TTFT、输出 SHA256 "
        "一致率/第一个差异字符位置以及淘汰/回退计数，不包含任何提示词或模型回复原文。"
        " / No prompt or model reply text is exported; only statistics, lengths, "
        "reused-token deltas, client TTFT, output SHA256 agreement, first-diff "
        "positions and cache eviction/fallback counters are included.",
        "",
        "## 运行配置 / Configuration",
        "",
        "|项 Item|值 Value|",
        "|---|---|",
        f"|策略 policy|{config['policy']}|",
        f"|会话数 sessions × 轮数 turns|{config['sessions']} × {config['turns']}|",
        f"|slots（主组 main）|{config['slots']}|",
        f"|prefix_tokens|{config['prefix_tokens']}|",
        f"|max_tokens|{config['max_tokens']}|",
        f"|chunk_tokens / prefix_alignment|{config['chunk_tokens']} / {config['chunk_tokens']}|",
        f"|压力反例 pressure|slots={config['pressure']['slots']}, "
        f"prefix_slots={config['pressure']['prefix_slots']}, "
        f"prefix_tokens={config['pressure']['prefix_tokens']}, "
        f"sessions={config['pressure']['sessions']}, 轮询 round-robin|",
        f"|GPU|{config.get('gpu') or 'n/a'}|",
        "",
        "三组定义：`A0` 关闭前缀缓存；`A1` 仅缓存输入前缀（prompt-only）；"
        "`A2` 同时缓存已送入模型的生成回答 KV（prompt + generated KV）。"
        " / Arms: A0 cache off, A1 prompt-only cache, A2 prompt + generated KV.",
        "",
        "## 1. 固定历史回放 / Fixed-history replay",
        "",
        "先用 A0 生成所有会话的三轮真实回答作为固定历史，再在 A0/A1/A2 上以完全相同的"
        "历史逐轮回放。每轮指标来自相同提示序列，可直接对比。"
        " / A0 first generates fixed three-turn histories; A0/A1/A2 then replay "
        "the exact same histories turn by turn.",
        "",
        "### 逐轮汇总 / Per-turn summary",
        "",
        *arm_table(fixed["summary"]),
        "",
        "### A2 − A1 增量 / A2 minus A1 deltas",
        "",
        *delta_table(fixed["summary"]),
        "",
        "### 输出 SHA256 一致性 / Output consistency vs A0",
        "",
        f"- 分组统计 / by arm: " + "; ".join(
            f"{arm}: {fixed['summary']['by_arm'][arm]['hash_matches_a0']}/"
            f"{fixed['summary']['by_arm'][arm]['requests']} "
            f"({100*fixed['summary']['by_arm'][arm]['hash_match_rate_a0']:.1f}%), "
            f"divergences={fixed['summary']['by_arm'][arm]['divergences_a0']}"
            for arm in ARMS),
        *consistency_lines(fixed["samples"]),
        "",
        "## 2. 真实闭环多轮 / Closed-loop multi-turn",
        "",
        "每组使用自己上一轮实际生成的回答继续下一轮追问。输出可能因回答路径不同而自然分叉；"
        "表中同时给出历史哈希一致率，便于区分历史变化与解码态 KV 的浮点差异。"
        " / Each arm continues from its own previous reply; history agreement "
        "with A0 is reported alongside output agreement.",
        "",
        "### 逐轮汇总 / Per-turn summary",
        "",
        *arm_table(closed["summary"]),
        "",
        "### A2 − A1 增量 / A2 minus A1 deltas",
        "",
        *delta_table(closed["summary"]),
        "",
        "### 输出与历史一致性 / Output and history consistency vs A0",
        "",
        *consistency_lines(closed["samples"]),
        "",
        "## 3. 高淘汰压力反例组 / Eviction-pressure counterexample",
        "",
        "配置为 `slots=2`、`prefix_slots=4`、小 `prefix_tokens` 预算，多个会话按轮次轮询，"
        "使 A2 保留更长的回答 KV 时更早挤出其他会话的空闲缓存。"
        " / slots=2, prefix_slots=4, a small prefix budget and round-robin session "
        "rotation; longer A2 entries can evict other sessions' idle KV earlier.",
        "",
        f"压力组配置 / Pressure config: slots={pressure['config']['slots']}, "
        f"prefix_slots={pressure['config']['prefix_slots']}, "
        f"prefix_tokens={pressure['config']['prefix_tokens']}, "
        f"sessions={pressure['config']['sessions']}, turns={pressure['config']['turns']}, "
        f"order={pressure['config']['order']}",
        "",
        "### 逐轮汇总 / Per-turn summary",
        "",
        *arm_table(pressure["summary"]),
        "",
        "### 反例结论（如实记录） / Honest counterexample finding",
        "",
    ]
    cmp=pressure["comparison"]
    lines.extend([
        f"- 总复用 / total reused: A1={cmp['reused_total_a1']}, "
        f"A2={cmp['reused_total_a2']}, Δ(A2−A1)="
        f"{cmp['reused_total_delta_a2_minus_a1']}",
        f"- 平均首字 / mean TTFT ms: A1={fmt(cmp['ttft_mean_ms_a1'])} ms, "
        f"A2={fmt(cmp['ttft_mean_ms_a2'])} ms, Δ(A2−A1)="
        f"{fmt(cmp['ttft_mean_ms_delta_a2_minus_a1'])} ms",
        f"- 淘汰次数 / evictions: A1={cmp['evictions_a1']}, "
        f"A2={cmp['evictions_a2']}, Δ(A2−A1)="
        f"{cmp['evictions_delta_a2_minus_a1']}",
        f"- 观察 / observed: 复用退化 reuse_regressed={cmp['reuse_regressed']}，"
        f"首字均值变慢 ttft_mean_increased={cmp['ttft_mean_increased']}，"
        f"淘汰增加 evictions_increased={cmp['evictions_increased']}",
    ])
    if cmp["reuse_regressed"] or cmp["ttft_mean_increased"]:
        lines.append("- 该反例组显示 A2 在本配置下出现总复用下降或首字退化。"
                     " / A2 regressed in this eviction-pressure configuration.")
    else:
        lines.append("- 本次运行未观察到 A2 总复用下降或首字均值退化；"
                     "仍保留了复用与淘汰原始数据供复核。"
                     " / No A2 reuse or mean-TTFT regression was observed in this run; "
                     "raw reuse/eviction data are retained.")
    lines.extend([
        "",
        "### 压力组输出一致性 / Pressure output consistency vs A0",
        "",
        *consistency_lines(pressure["samples"]),
        "",
        "## 校验与说明 / Validation notes",
        "",
        "- 采集时逐条校验：`ok==True`、`status==200`、`prefix_generated` 与组别一致、"
        "`prefix_fallbacks==0`、`reused_prompt_tokens < prompt`、"
        "`prefill_tokens == prompt - reused_prompt_tokens`、"
        "A2 的 `committed_answer_tokens` 等于实际送入模型的回答 token 数并符合 "
        "`pos - prompt` 规则（长度截断时不包含最后采样但未送入模型的 token）。",
        "- 客户端首字 `ttft_ms` 从请求发送计到收到首个非空文本增量。"
        " / Client TTFT is measured from request send to first non-empty text delta.",
        "- 贪心解码在复用解码态 KV 与重新预填充之间可能存在浮点归约差异，"
        "因此报告如实记录 SHA256 一致率与首个字符差异位置，不强行要求 100% 字节一致。"
        " / Greedy text may diverge slightly between cached decode KV and re-prefill; "
        "agreement and first-diff positions are reported honestly.",
        "- 复算 / reproduce:",
        "",
        "~~~bash",
        f"python3 tools/prefix_generated_bench.py --out {config['out']} "
        f"--sessions {config['sessions']} --slots {config['slots']} "
        f"--prefix-tokens {config['prefix_tokens']} --max-tokens {config['max_tokens']}",
        "~~~",
        "",
    ])
    return "\n".join(lines)


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    gpu=device()
    pressure_prefix=min(args.prefix_tokens,PRESSURE_PREFIX_CAP)
    config=dict(
        workload=TAG,
        out=str(args.out),
        policy="fcfs",
        sessions=args.sessions,
        turns=TURNS,
        slots=args.slots,
        prefix_tokens=args.prefix_tokens,
        max_tokens=args.max_tokens,
        chunk_tokens=CHUNK_TOKENS,
        engine_slots=max(args.slots,4),
        arms={
            arm:dict(prefix_tokens=0 if arm=="A0" else args.prefix_tokens,
                     prefix_generated=ARM_CONFIG[arm]["generated"],
                     label=ARM_CONFIG[arm]["label"])
            for arm in ARMS},
        pressure=dict(
            slots=PRESSURE_SLOTS,
            prefix_slots=PRESSURE_PREFIX_SLOTS,
            prefix_tokens=pressure_prefix,
            sessions=PRESSURE_SESSIONS,
            turns=TURNS,
            order="round_robin"),
        gpu=gpu,
        fingerprints={
            "tokenflow":file_sha("build/tokenflow"),
            "qwen.gguf":file_sha(".local/qwen.gguf"),
        },
    )
    main_sessions=build_main_sessions(args.sessions)
    print(f"generating fixed histories: sessions={args.sessions} turns={TURNS}",
          flush=True)
    main_history,generation_rows=generate_histories(
        main_sessions,slots=args.slots,max_tokens=args.max_tokens,
        tag="fixed-generation")
    fixed_rows=replay_fixed(
        main_history,args=args,slots=args.slots,prefix_tokens=args.prefix_tokens,
        tag="fixed",pressure=False)
    closed_rows=replay_closed_loop(
        main_sessions,args=args,slots=args.slots,prefix_tokens=args.prefix_tokens,
        tag="closed")
    pressure_sessions=build_pressure_sessions()
    print(f"generating eviction-pressure histories: sessions={PRESSURE_SESSIONS} "
          f"turns={TURNS}",flush=True)
    pressure_history,pressure_generation=generate_histories(
        pressure_sessions,slots=PRESSURE_SLOTS,max_tokens=args.max_tokens,
        tag="pressure-generation")
    pressure_rows=replay_fixed(
        pressure_history,args=args,slots=PRESSURE_SLOTS,
        prefix_tokens=pressure_prefix,tag="pressure",pressure=True)
    fixed_summary=summarize_group(fixed_rows)
    closed_summary=summarize_group(closed_rows)
    pressure_summary=summarize_group(pressure_rows)
    summary=dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime()),
        config=config,
        fixed_history=dict(
            generation=generate_summary(generation_rows),
            samples=fixed_rows,
            summary=fixed_summary,
        ),
        closed_loop=dict(
            samples=closed_rows,
            summary=closed_summary,
        ),
        eviction_pressure=dict(
            config=dict(
                slots=PRESSURE_SLOTS,
                prefix_slots=PRESSURE_PREFIX_SLOTS,
                prefix_tokens=pressure_prefix,
                sessions=PRESSURE_SESSIONS,
                turns=TURNS,
                order="round_robin",
                max_tokens=args.max_tokens,
            ),
            generation=generate_summary(pressure_generation),
            samples=pressure_rows,
            summary=pressure_summary,
            comparison=pressure_comparison(pressure_summary),
        ),
    )
    (args.out/"summary.json").write_text(
        json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
        encoding="utf8",newline="\n")
    (args.out/"report.md").write_text(
        render_report(summary),encoding="utf8",newline="\n")
    print(f"wrote {args.out/'summary.json'} and {args.out/'report.md'}",flush=True)
    print("fixed-history A2-A1 reuse delta (mean by turn):",
          {turn:fixed_summary["deltas_a2_minus_a1"][str(turn)]["reused_mean"]
           for turn in range(1,TURNS+1)},flush=True)
    comparison=summary["eviction_pressure"]["comparison"]
    print("eviction-pressure counterexample:",
          {key:comparison[key] for key in
           ("reused_total_a1","reused_total_a2",
            "reused_total_delta_a2_minus_a1","ttft_mean_ms_delta_a2_minus_a1",
            "evictions_delta_a2_minus_a1","reuse_regressed",
            "ttft_mean_increased")},flush=True)


def parse_args():
    cli=argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--out",type=Path,default=Path("build/prefix-generated"),
                     help="output directory (default: build/prefix-generated)")
    cli.add_argument("--sessions",type=int,default=6,
                     help="multi-turn sessions, 3 turns each (default: 6)")
    cli.add_argument("--slots",type=int,default=1,
                     help="server execution slots, e.g. 1 or 4 (default: 1)")
    cli.add_argument("--prefix-tokens",type=int,default=4096,
                     help="idle prefix position budget, e.g. 4096 or tight 1024 "
                          "(default: 4096)")
    cli.add_argument("--max-tokens",type=int,default=128,
                     help="max output tokens per turn (default: 128)")
    args=cli.parse_args()
    if args.sessions<1:
        cli.error("--sessions must be positive")
    if not 1<=args.slots<=8:
        cli.error("--slots must be in 1..8")
    if not 64<=args.prefix_tokens<=8192:
        cli.error("--prefix-tokens must be in 64..8192")
    if not 1<=args.max_tokens<=512:
        cli.error("--max-tokens must be in 1..512")
    return args


if __name__=="__main__":
    run(parse_args())
