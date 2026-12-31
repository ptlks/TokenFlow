"""Run against a real GPU server. No model output or prompt text goes into the log."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare import instance,metrics,PORT

SLOTS=1
PREFIX_TOKENS=4096
CHUNK_TOKENS=64
# (name, prefix cache enabled, prefix token limit, generated KV enabled)
ARMS=(
    ("A0",False,0,False),
    ("A1",True,PREFIX_TOKENS,False),
    ("A2",True,PREFIX_TOKENS,True),
)


def wait_until(condition,timeout=30):
    deadline=time.monotonic()+timeout
    state=None
    while time.monotonic()<deadline:
        state=metrics()
        if condition(state):
            return state
        time.sleep(.005)
    raise AssertionError(state)


def idle():
    state=wait_until(lambda s:not any(s[k] for k in
        ("active","queued","outstanding","positions","reserved",
         "pending_frames","pending_bytes","prefix_defer_active")),timeout=30)
    assert state["outstanding"]==state["active"]==state["reserved"]==0,state
    return state


def chat(messages,max_tokens,cache_key=None):
    """Return (record, text). The caller keeps text in memory and never logs it."""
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


def rejected(env):
    run_env=dict(os.environ)
    for key in list(run_env):
        if key.startswith("TOKENFLOW_"):
            del run_env[key]
    run_env.update(env)
    started=time.monotonic()
    proc=subprocess.run(["bash","tools/serve.sh",str(PORT),"fcfs","8192"],
                        env=run_env,capture_output=True,text=True,timeout=30)
    elapsed=time.monotonic()-started
    assert proc.returncode!=0,(env,proc.returncode)
    assert proc.stderr.strip(),"missing startup error message"
    assert elapsed<10,("startup validation exceeded model-free bound",env,elapsed)


def check_startup_validation():
    rejected({"TOKENFLOW_PREFIX_GENERATED":"1","TOKENFLOW_PREFIX_TOKENS":"0",
              "TOKENFLOW_SLOTS":"1","TOKENFLOW_ENGINE_SLOTS":"1"})
    print("startup validation passed: PREFIX_GENERATED=1 rejects PREFIX_TOKENS=0",
          flush=True)


def check_protocol(record,arm,prefix_limit):
    def require(ok,message):
        if not ok:
            raise AssertionError(f"{arm}: {message}")
    require(record.get("ok") is True,
            f"request failed status={record.get('status')} error={record.get('error')}")
    require(record.get("status")==200,"unexpected HTTP status")
    require(record.get("finish") in ("stop","length"),"invalid finish reason")
    prompt=record.get("prompt")
    tokens=record.get("tokens")
    require(type(prompt) is int and prompt>0,"invalid prompt length")
    require(type(tokens) is int and tokens>=1,"invalid output length")
    fed=tokens-int(record["finish"]=="length")
    require(fed>=0,"negative committed token count")
    has_committed="committed_answer_tokens" in record
    if arm=="A2":
        require(has_committed,"missing committed_answer_tokens")
    if has_committed:
        committed=record["committed_answer_tokens"]
        require(type(committed) is int and committed>=0,
                "invalid committed_answer_tokens")
        if "pos" in record:
            pos=record["pos"]
            require(type(pos) is int,"invalid pos")
        if arm=="A2":
            if "pos" in record:
                require(record["pos"]==prompt+committed,
                        "committed_answer_tokens disagrees with pos - prompt")
            require(committed==fed,
                    "committed_answer_tokens disagrees with model-fed answer tokens")
        else:
            require(committed in (0,fed),
                    "committed_answer_tokens disagrees with model-fed answer tokens")
            if committed and "pos" in record:
                require(record["pos"]==prompt+committed,
                        "committed_answer_tokens disagrees with pos - prompt")
    if "pos" in record:
        require(type(record["pos"]) is int and record["pos"]==prompt+fed,
                "pos disagrees with model-fed answer tokens")
    reused=record.get("reused_prompt_tokens",0)
    require(type(reused) is int and 0<=reused<prompt,
            "invalid reused_prompt_tokens")
    if prefix_limit:
        require("reused_prompt_tokens" in record,"missing reused_prompt_tokens")
    timing=record.get("timing_v1")
    if isinstance(timing,dict):
        require(timing.get("prefill_tokens")==prompt-reused,
                "prefill_tokens disagrees with prompt - reused")
        require(timing.get("decode_tokens")==fed,
                "decode_tokens disagrees with committed answer tokens")
    return reused


def check_cancel(cache_on):
    prompt=(" z"*700+
            "\nList all integers from 1 to 500 in order separated by commas. "
            "Output only the list.")
    messages=[{"role":"user","content":prompt}]
    key="pg-cancel" if cache_on else None
    before=metrics()
    assert before["idle_prefix_tokens"]==0,"cancel check requires fresh idle cache"
    body={"stream":True,"messages":messages,"max_tokens":192}
    if key is not None:
        body["prompt_cache_key"]=key
    client=http.client.HTTPConnection("127.0.0.1",PORT,timeout=30)
    try:
        client.request("POST","/v1/chat/completions",json.dumps(body,ensure_ascii=False))
        with client.getresponse() as response:
            assert response.status==200
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                chunk=json.loads(line[6:])
                if "error" in chunk:
                    raise AssertionError("stream error before cancel")
                if chunk["choices"][0]["delta"]["content"]:
                    break
            else:
                raise AssertionError("no generated text before abort")
    finally:
        client.close()
    after=idle()
    assert after["cancelled"]==before["cancelled"]+1,(before["cancelled"],after["cancelled"])
    assert after["idle_prefix_tokens"]==0,"cancelled request left idle prefix KV"
    assert after["prefix_fallbacks"]==0,"prefix fallback on cancellation"
    retry,text=chat(messages,8,key)
    assert retry.get("ok"),retry.get("error")
    assert retry.get("reused_prompt_tokens",0)==0,"cancelled prefix was cached"
    after_retry=idle()
    assert after_retry["prefix_fallbacks"]==0,"prefix fallback after cancellation"
    return {"cancelled":1,"idle_after_cancel":0,"retry_reused":0,
            "retry_chars":len(text)}


ZH_MATERIAL=("缓存可以在不改变模型参数的前提下复用先前的计算结果。"
             "在长对话中，前一轮的输入与回答常常会在下一轮原样出现。"
             "如果服务端保留了这些位置对应的键值状态，就可以减少重复预填充。")
SCENARIOS=(
    dict(name="zh_long",long_first=True,turns=(
        dict(user=ZH_MATERIAL+"\n请从 1 数到 200，用英文逗号分隔，只输出数字列表，不要解释。",
             max_tokens=160),
        dict(user="上面只输出了列表的开头。请只输出上面列表的最后一个数字，不要解释。",
             max_tokens=24),
    )),
    dict(name="en_code",long_first=True,turns=(
        dict(user=("The following coding task is part of a multi-turn session. "
                   "Keep the answer self-contained and deterministic.\n"
                   "Write a complete Python script with three functions: "
                   "`sum_squares(n)`, `sum_cubes(n)`, and `main()`. Each function "
                   "needs type hints and a docstring. `main()` prints a table for "
                   "n=1..20. Put the entire script in one ```python code block and "
                   "output nothing else."),
             max_tokens=192),
        dict(user=("Add a function `fourth_sum(n)` with a docstring and type hint to "
                   "the script above. Return only the full updated ```python code "
                   "block, and keep the existing functions unchanged."),
             max_tokens=192),
    )),
    dict(name="length_cap",long_first=True,truncate=True,turns=(
        dict(user=(" x"*90+
                   "\nList all integers from 1 to 500 in order, separated by commas. "
                   "Output only the list."),
             max_tokens=96),
        dict(user="What is the last integer in the list above? Output only the number.",
             max_tokens=16),
    )),
    dict(name="short_boundary",long_first=False,turns=(
        dict(user=(" x"*120+"\nWhat is 19 + 23? Output only the number."),
             max_tokens=16),
        dict(user=("\n  \nWhat is the square of the number above? Output only the number, "
                   "with a trailing space if needed. "),
             max_tokens=16),
    )),
)


def first_difference(left,right):
    for index,(a,b) in enumerate(zip(left,right)):
        if a!=b:
            return index
    return min(len(left),len(right)) if len(left)!=len(right) else None


def run_turns(arm,cache_on,scenario):
    messages=[]
    rows=[]
    for number,turn in enumerate(scenario["turns"],1):
        messages.append({"role":"user","content":turn["user"]})
        key=f"pg-{scenario['name']}" if cache_on else None
        before=idle()
        record,text=chat(messages,turn["max_tokens"],key)
        after=idle()
        reused=check_protocol(record,arm,PREFIX_TOKENS if cache_on else 0)
        assert after.get("prefix_generated") is (arm=="A2"),(
            arm,after.get("prefix_generated"))
        assert after["prefix_fallbacks"]==0,("prefix fallback",arm,after["prefix_fallbacks"])
        assert after["idle_prefix_tokens"]<=after["prefix_limit"],after
        if cache_on:
            assert after["prefix_lookups"]==before["prefix_lookups"]+1,(arm,number)
            assert after["prefix_hits"]-before["prefix_hits"]==int(reused>0),(arm,number)
        if number==1:
            assert reused==0,("cold turn reused prefix",arm,scenario["name"])
        if scenario.get("truncate") and number==1:
            assert record["finish"]=="length",record["finish"]
            assert record["tokens"]==96,record["tokens"]
            if arm=="A2":
                assert record.get("committed_answer_tokens")==95,(
                    "length cap committed tokens",record.get("committed_answer_tokens"))
        rows.append(dict(turn=number,record=record,text=text,reused=reused,
                         ttft_ms=record.get("ttft_ms")))
        messages.append({"role":"assistant","content":text})
    return rows


def run():
    check_startup_validation()
    results={arm:{} for arm,_,_,_ in ARMS}
    cancel={}
    for arm,cache_on,prefix_limit,generated in ARMS:
        with instance("fcfs",slots=SLOTS,prefix_tokens=prefix_limit,
                      prefix_generated=generated,chunk_tokens=CHUNK_TOKENS,
                      request_timing=True):
            state=metrics()
            assert state["slots"]==SLOTS,state
            assert state["prefix_limit"]==prefix_limit,state
            assert state["chunk_tokens"]==CHUNK_TOKENS,state
            assert state["prefix_alignment"]==(CHUNK_TOKENS if cache_on else 1),state
            assert state.get("prefix_generated") is generated,(
                arm,state.get("prefix_generated"))
            cancel[arm]=check_cancel(cache_on)
            for scenario in SCENARIOS:
                results[arm][scenario["name"]]=run_turns(arm,cache_on,scenario)
            final=idle()
            assert final.get("prefix_generated") is generated
            assert final["prefix_fallbacks"]==0,"prefix fallback in arm"
            assert final["completed"]==sum(
                len(sc["turns"]) for sc in SCENARIOS)+1,final["completed"]

    # Protocol and cross-arm checks, plus honest greedy-output comparison.
    consistency={}
    pair_counts={("A1","A0"):[0,0],("A2","A0"):[0,0],("A2","A1"):[0,0]}
    divergences=[]
    reuse_deltas={}
    print(f"metrics prefix_generated: A0=False A1=False A2=True; "
          f"cancel checks: {cancel}",flush=True)
    for scenario in SCENARIOS:
        name=scenario["name"]
        turns=len(scenario["turns"])
        for index in range(turns):
            number=index+1
            cells={}
            for arm,_,_,_ in ARMS:
                row=results[arm][name][index]
                record=row["record"]
                reused=row["reused"]
                cells[arm]=dict(
                    prompt=record["prompt"],reused=reused,
                    prefill=record["prompt"]-reused,
                    committed=record.get("committed_answer_tokens"),
                    pos=record.get("pos"),
                    tokens=record["tokens"],finish=record["finish"],
                    sha=record["output_sha256"],chars=record["output_chars"],
                    ttft_ms=row["ttft_ms"],text=row["text"])
            if scenario.get("truncate") and number==1:
                assert cells["A2"]["finish"]=="length" and cells["A2"]["tokens"]==96
                assert cells["A2"]["committed"]==95,cells["A2"]["committed"]
                for check_arm,_,_,_ in ARMS:
                    if cells[check_arm]["committed"] not in (None,0):
                        assert cells[check_arm]["committed"]==95,(
                            check_arm,cells[check_arm]["committed"])
                upper=((cells["A2"]["prompt"]+95)//CHUNK_TOKENS)*CHUNK_TOKENS
                turn2=results["A2"][name][1]
                assert turn2["reused"]<=upper,(
                    "length cap cached unfed token",turn2["reused"],upper)
            if number==2:
                delta=cells["A2"]["reused"]-cells["A1"]["reused"]
                reuse_deltas[name]=delta
                if scenario["long_first"]:
                    assert cells["A2"]["reused"]>cells["A1"]["reused"],(
                        f"{name}: A2 reuse did not exceed A1",
                        cells["A1"]["reused"],cells["A2"]["reused"])
                    assert delta>=CHUNK_TOKENS,(
                        f"{name}: A2-A1 reuse delta {delta} < {CHUNK_TOKENS}")
                else:
                    assert cells["A2"]["reused"]>=cells["A1"]["reused"],(
                        f"{name}: A2 reuse below A1",
                        cells["A1"]["reused"],cells["A2"]["reused"])
            # Pairwise full-output SHA256 comparison and first character difference.
            for left_arm,right_arm in pair_counts:
                left,right=cells[left_arm],cells[right_arm]
                equal=left["sha"]==right["sha"]
                pair_counts[(left_arm,right_arm)][1]+=1
                if equal:
                    pair_counts[(left_arm,right_arm)][0]+=1
                    diff=None
                else:
                    diff=first_difference(left["text"],right["text"])
                    divergences.append((name,number,left_arm,right_arm,diff,
                                        left["sha"],right["sha"]))
            consistency[(name,number)]={
                arm:{key:cells[arm][key] for key in
                     ("prompt","reused","prefill","committed","pos","tokens",
                      "finish","sha","chars","ttft_ms")}
                for arm,_,_,_ in ARMS}
            summary=" ".join(
                f"{arm}[reuse={cells[arm]['reused']},prefill={cells[arm]['prefill']},"
                f"tokens={cells[arm]['tokens']},{cells[arm]['finish']},"
                f"committed={cells[arm]['committed']},sha={cells[arm]['sha']}]"
                for arm,_,_,_ in ARMS)
            print(f"{name} turn {number}: {summary} "
                  f"A2-A1-reuse={cells['A2']['reused']-cells['A1']['reused']}",
                  flush=True)
    total=len(pair_counts[("A1","A0")])
    rates={f"{a}_vs_{b}":f"{hit}/{count} ({100*hit/count:.1f}%)"
           for (a,b),(hit,count) in pair_counts.items()}
    print(f"greedy output consistency vs cold-prefix A0: {rates}");
    if divergences:
        for name,number,left,right,diff,left_sha,right_sha in divergences:
            print(f"  divergence {name} turn {number}: {left} vs {right} "
                  f"first_char_diff={diff} sha_{left}={left_sha} sha_{right}={right_sha}")
    else:
        print("  no greedy output divergence across A0/A1/A2")
    print(f"long-turn A2-A1 reuse deltas (tokens): {reuse_deltas}")
    print("prefix_generated HTTP checks passed: startup rejection, protocol "
          "invariants, A2 reuse > A1 on long turns, length cap, short boundary "
          "follow-up, cancellation leaves no cache",flush=True)


if __name__=="__main__":
    run()
