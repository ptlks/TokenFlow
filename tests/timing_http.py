"""Verify server timings against SSE events, queueing, and actual token counters."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare import instance,metrics
from dialogue import request
from prefix_bench import idle
from timing_report import phases


def run():
    with instance("fcfs",slots=1,request_timing=True,prefix_tokens=1024):
        assert metrics()["request_timing"]
        text=" x"*784+"\nCount all integers from 1 to 1000."
        before=idle()
        with ThreadPoolExecutor(6) as pool:
            at=time.monotonic()+.1
            jobs=[pool.submit(request,(str(i),"en",text),i,at,24) for i in range(6)]
            results=[j.result() for j in jobs]
        after=idle()
        assert max(s["timing_v1"]["queue_ms"] for s in results)>100
        for s in results:
            phases(s)
        assert sum(s["timing_v1"]["prefill_tokens"] for s in results)==after["prefill_tokens"]-before["prefill_tokens"]
        assert sum(s["timing_v1"]["decode_tokens"] for s in results)==after["decode_tokens"]-before["decode_tokens"]
        # Exercise multibyte chunks and a cache hit as well as cold inputs.
        prompt=("unicode","zh","请用中文介绍一下树和森林的区别。"*30)
        for _ in range(2):
            s=request(prompt,0,time.monotonic(),24,cache_key="chinese")
            phases(s)
            idle()
        assert s["reused_prompt_tokens"]>0 and s["timing_v1"]["prefill_tokens"]<64
    with instance("fcfs",slots=4,step_tokens=64,request_timing=True):
        with ThreadPoolExecutor(4) as pool:
            at=time.monotonic()+.1
            results=[pool.submit(request,(str(i),"en",text),i,at,24) for i in range(4)]
            for r in results:
                phases(r.result())
        idle()
    print("timing HTTP checks passed: queued requests, multibyte text, prefix hit and shared budget")


if __name__=="__main__":
    run()
