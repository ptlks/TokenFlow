"""Run against a real GPU server. No model output or prompt text goes into the log."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare import instance,metrics,PORT
from dialogue import request
from prefix_bench import idle


def submit(text,key,when=None):
    r=request(("test","en",text),0,when or time.monotonic(),12,cache_key=key,verify_output=True)
    assert r.get("ok"),r
    return r


def single(text,key):
    before=idle()
    r=submit(text,key)
    after=idle()
    hit=r["reused_prompt_tokens"]
    assert after["prefill_tokens"]-before["prefill_tokens"]==r["prompt"]-hit
    assert after["reused_prompt_tokens"]-before["reused_prompt_tokens"]==hit
    assert after["idle_prefix_tokens"]<=after["prefix_limit"]
    assert after["prefix_fallbacks"]==0
    assert not after["request_timing"] and "timing_v1" not in r
    return r


def abort(key,text,decode):
    client=http.client.HTTPConnection("127.0.0.1",PORT,timeout=30)
    before=idle()
    body=dict(messages=[dict(role="user",content=text)],prompt_cache_key=key,
              max_tokens=512,stream=True)
    try:
        client.request("POST","/v1/chat/completions",json.dumps(body))
        with client.getresponse() as res:
            assert res.status==200
            if decode:
                for line in res:
                    if line.startswith(b"data: "):
                        assert b"delta" in line
                        break
                else:
                    raise AssertionError("no generated data")
            else:
                for _ in range(500):
                    s=metrics()
                    if 0<s["positions"]<3000:
                        assert s["tokens"]==before["tokens"]
                        break
                    time.sleep(.002)
                else:
                    raise AssertionError("no prefill in progress")
    finally:
        client.close()
    after=idle()
    assert after["cancelled"]==before["cancelled"]+1
    assert not after["idle_prefix_tokens"]


def check_custom_chunk():
    with instance("fcfs",slots=1,prefix_tokens=1024,chunk_tokens=31):
        state=metrics()
        assert state["chunk_tokens"]==state["prefix_alignment"]==31,(
            state["chunk_tokens"],state["prefix_alignment"])
        text=" x"*400+"\nWhat is 12+13? Output only the number."
        cold=single(text,"aligned")
        warm=single(text,"aligned")
        assert cold["reused_prompt_tokens"]==0
        assert warm["reused_prompt_tokens"]==(warm["prompt"]-1)//31*31
        assert cold["output_sha256"]==warm["output_sha256"]
    print("custom chunk and prefix alignment verified")


def run():
    a=" x"*480+"\nWhat is 19+23? Output only the number."
    b=" y"*480+"\nWhat is 12+13? Output only the number."
    with instance("fcfs",budget=4096,prefix_tokens=1400,slots=2,step_tokens=64):
        assert metrics()["prefix_limit"]==1400
        rejected=metrics()["rejected"]
        for key in ("", "a"*97, "space key", 42):
            assert request(("bad","en",a),0,time.monotonic(),12,cache_key=key)["status"]==400
            rejected+=1
            assert metrics()["rejected"]==rejected
        assert not single(a,None)["reused_prompt_tokens"] and not idle()["idle_prefix_tokens"]
        first=single(a,"A")
        assert first["reused_prompt_tokens"]==0
        again=single(a,"A")
        assert again["reused_prompt_tokens"]==(again["prompt"]-1)//64*64
        assert first["output_sha256"]==again["output_sha256"]
        assert not single(a,"B")["reused_prompt_tokens"]
        alt=single(a.replace("19+23","18+23"),"A")
        assert 448<=alt["reused_prompt_tokens"]<alt["prompt"]-1
        # Prime distinct prefixes and reuse in reverse order under a shared step cap.
        single(a,"left")
        single(b,"right")
        with ThreadPoolExecutor(2) as pool:
            target=time.monotonic()+.1
            jobs=[pool.submit(submit,text,key,target) for text,key in [(b,"right"),(a,"left")]]
            for job in jobs:
                s=job.result()
                assert s["reused_prompt_tokens"]==(s["prompt"]-1)//64*64
        assert idle()["prefix_fallbacks"]==0
        # The large active reservation leaves insufficient room for either idle entry.
        long=" z"*3450+"\nList all integers from one to 1000 in order separated by commas."
        before=idle()
        abort("cancel",long,False)
        assert idle()["prefix_evictions"]>=before["prefix_evictions"]+2
        assert single(long,"cancel")["reused_prompt_tokens"]==0
        assert idle()["idle_prefix_tokens"]==1344
        before=idle()
        abort("cancel",long,True)
        assert idle()["reused_prompt_tokens"]==before["reused_prompt_tokens"]+1344
        assert not single(long,"cancel")["reused_prompt_tokens"]
        assert not idle()["prefix_fallbacks"]
        print("prefix checks passed: key, exact, partial, batch, eviction, prefill and decode aborts")


if __name__=="__main__":
    run()
    check_custom_chunk()
