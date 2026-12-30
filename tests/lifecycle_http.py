"""Real Qwen lifetime checks at queue, prefill, decode, and post-cancel reuse."""
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare import instance,metrics,PORT
from dialogue import request

COUNT="List all integers from one to 1000 in order separated by commas."


def until(condition, timeout=12):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        s=metrics()
        assert 0<=s["positions"]<=s["reserved"]<=s["kv_budget"]
        if condition(s):
            return s
        time.sleep(.005)
    raise AssertionError(s)


def idle():
    return until(lambda s:not any(s[k] for k in ("active","queued","positions","outstanding",
                                                 "reserved","pending_frames","pending_bytes")))


@contextmanager
def stream(text):
    conn=http.client.HTTPConnection("127.0.0.1",PORT,timeout=20)
    try:
        body=dict(messages=[dict(role="user",content=text)],max_tokens=512,stream=True)
        conn.request("POST","/v1/chat/completions",json.dumps(body))
        with conn.getresponse() as response:
            assert response.status==200
            yield response
    finally:
        conn.close()


def first_chunk(response):
    for line in response:
        if line.startswith(b"data: ") and line.strip()!=b"data: [DONE]":
            chunk=json.loads(line[6:])
            if chunk["choices"][0]["delta"]["content"]:
                return
    raise AssertionError("no text received")


def reuse():
    s=request(("probe","en","Answer with a single word. What color is snow?"),0,time.monotonic(),16)
    assert s.get("ok") and s["tokens"]>0,s
    return idle()


with instance("fcfs",slots=1,step_tokens=32):
    start=reuse()
    assert start["slots"]==1 and start["step_token_budget"]==32
    for i in range(3):
        before=idle()
        with stream(" x"*3200+"\n"+COUNT):
            during=until(lambda x:0<x["positions"]<3100 and x["active"]==1)
            assert during["tokens"]==before["tokens"]
        assert idle()["cancelled"]==before["cancelled"]+1
        with stream(COUNT) as current:
            first_chunk(current)
            with stream(COUNT):
                until(lambda s:s["queued"]==1)
            until(lambda s:s["queued"]==0 and s["active"]==1 and
                  s["cancelled"]==before["cancelled"]+2)
        assert idle()["cancelled"]==before["cancelled"]+3
        end=reuse()
        assert end["completed"]==before["completed"]+1
    assert end["peak_step_tokens"]==32 and end["write_overflows"]==0
    print("3 queue + 3 prefill + 3 decode cancellations, 3 clean reuses",flush=True)
