"""Run against a real GPU server. No model output or prompt text goes into the log."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare import instance,metrics,PORT
from dialogue import request


def wait_until(condition,timeout=15):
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
         "pending_frames","pending_bytes","prefix_defer_active")),timeout=20)
    assert state["outstanding"]==state["active"]==state["reserved"]==state["prefix_defer_active"]==0
    return state


def rejected(env,policy="fcfs",extra=()):
    run_env=dict(os.environ)
    for key in list(run_env):
        if key.startswith("TOKENFLOW_"):
            del run_env[key]
    run_env.update(env)
    started=time.monotonic()
    proc=subprocess.run(["bash","tools/serve.sh",str(PORT),policy,"8192",*extra],
                        env=run_env,capture_output=True,text=True,timeout=30)
    elapsed=time.monotonic()-started
    assert proc.returncode!=0,(env,policy,proc.returncode,proc.stdout,proc.stderr)
    assert proc.stderr.strip(),"missing startup error message"
    assert elapsed<10,("startup validation exceeded model-free bound",env,policy,elapsed)


def check_startup_validation():
    base={"TOKENFLOW_PREFIX_TOKENS":"2048","TOKENFLOW_PREFIX_DEFER_MS":"100",
          "TOKENFLOW_SLOTS":"2","TOKENFLOW_ENGINE_SLOTS":"4",
          "TOKENFLOW_PREFIX_SLOTS":"4"}
    for value in ("-1","1001","abc"):
        rejected({**base,"TOKENFLOW_PREFIX_DEFER_MS":value})
    no_prefix={**base,"TOKENFLOW_PREFIX_TOKENS":"0"}
    no_prefix.pop("TOKENFLOW_PREFIX_SLOTS")
    rejected(no_prefix)
    rejected(base,policy="adaptive")
    rejected({**base,"TOKENFLOW_STEP_TOKENS":"64"})
    rejected(base,extra=("2000","predict"))
    print("startup validation passed: range, prefix cache, policy, step budget and admission",flush=True)


def check_default_off():
    text=" x"*480+"\nWhat is 19+23? Output only the number."
    with instance("fcfs",slots=2,engine_slots=4,prefix_slots=4,prefix_tokens=2048,
                  prefix_defer_ms=0,request_timing=True):
        state=metrics()
        assert state["prefix_defer_ms"]==0,state
        assert all(state[k]==0 for k in ("prefix_deferred","prefix_defer_active",
            "prefix_defer_timeout","prefix_defer_completed","prefix_defer_hits",
            "prefix_defer_cancelled","prefix_defer_over_cap","prefix_defer_low_gain",
            "prefix_defer_revised")),state
        result=request(("off","en",text),0,time.monotonic(),16,
                       cache_key="off-key",verify_output=True)
        assert result.get("ok"),result
        assert "timing_v1" in result and "prefix_defer_v1" not in result,result
        state=idle()
        assert state["prefix_defer_ms"]==0 and state["prefix_defer_active"]==0
    print("default-off checks passed: no prefix_defer_v1 and zero defer state",flush=True)


def check_deferred_hit():
    base=" x"*1500+"\nCount all integers from 1 to 100 in order."
    follow=base+"\nList the same integers again, one per line."
    other=" y"*900+"\nWhat is 12+13? Output only the number."
    with instance("fcfs",slots=2,engine_slots=4,prefix_slots=4,prefix_tokens=2048,
                  prefix_defer_ms=600,request_timing=True),ThreadPoolExecutor(3) as pool:
        state=metrics()
        assert (state["slots"],state["engine_slots"],state["prefix_slots"],
                state["prefix_limit"],state["prefix_defer_ms"],state["request_timing"])==(
                    2,4,4,2048,600,True),state
        assert state["chunk_tokens"]==64 and state["step_token_budget"]==0,state
        start_tokens=state["tokens"]
        start=time.monotonic()+.1
        a1=pool.submit(request,("a1","en",base),0,start,16,cache_key="A",verify_output=True)
        # Wait until A1 has emitted a few tokens; its remaining decode tail is
        # then cheap enough to wait for, while still leaving time to observe B1.
        wait_until(lambda s:s["active"]==1 and s["tokens"]>=start_tokens+4,timeout=30)
        a2=pool.submit(request,("a2","en",follow),1,time.monotonic()+.01,24,
                       cache_key="A",verify_output=True)
        wait_until(lambda s:s["prefix_defer_active"]>=1 and s["queued"]>=1,timeout=10)
        b1=pool.submit(request,("b1","en",other),2,time.monotonic()+.01,16,
                       cache_key="B",verify_output=True)
        observed=False
        deadline=time.monotonic()+5
        while time.monotonic()<deadline and not b1.done():
            state=metrics()
            if state["active"]==2 and state["prefix_defer_active"]==1:
                observed=True
                break
            time.sleep(.002)
        a1_result,a2_result,b1_result=a1.result(),a2.result(),b1.result()
        assert a1_result.get("ok"),a1_result
        assert a2_result.get("ok"),a2_result
        assert b1_result.get("ok"),b1_result
        event=a2_result.get("prefix_defer_v1")
        assert isinstance(event,dict),a2_result
        assert event["parent_hit"] is True,event
        assert event["reason"]=="completed",event
        assert a2_result["reused_prompt_tokens"]>0,a2_result
        assert event["defer_ms"]>0,event
        assert 0<=event["defer_ms"]<=a2_result["timing_v1"]["queue_ms"]+1e-6,(event,a2_result["timing_v1"])
        assert event["overrun_ms"]>=0,event
        assert observed,"B1 did not run beside the deferred wait"
        other_event=b1_result.get("prefix_defer_v1")
        assert isinstance(other_event,dict),b1_result
        assert other_event["defer_ms"]==0 and other_event["parent_hit"] is False,other_event
        assert other_event["reason"]!="completed",other_event
        state=idle()
        assert state["prefix_deferred"]>=1 and state["prefix_defer_completed"]>=1,state
        assert state["prefix_defer_hits"]>=1 and state["prefix_defer_active"]==0,state
    print("deferred parent hit passed: A2 waited, reused and B1 bypassed it",flush=True)


def check_long_parent():
    base=" z"*700+"\nCount from 1 to 100 in order."
    follow=base+"\nRepeat the same list once."
    def timed(*args,**kwargs):
        result=request(*args,**kwargs)
        return result,time.monotonic()
    with instance("fcfs",slots=2,engine_slots=4,prefix_slots=4,prefix_tokens=2048,
                  prefix_defer_ms=100,request_timing=True),ThreadPoolExecutor(2) as pool:
        assert metrics()["prefix_defer_ms"]==100
        a1=pool.submit(timed,("a1","en",base),0,time.monotonic()+.1,256,
                       cache_key="L",verify_output=True)
        wait_until(lambda s:s["active"]==1 and s["positions"]>0,timeout=30)
        a2=pool.submit(timed,("a2","en",follow),1,time.monotonic()+.01,16,
                       cache_key="L",verify_output=True)
        a2_result,a2_end=a2.result()
        a1_result,a1_end=a1.result()
        assert a1_result.get("ok"),a1_result
        assert a2_result.get("ok"),a2_result
        event=a2_result.get("prefix_defer_v1")
        assert isinstance(event,dict),a2_result
        assert event["reason"] in ("over_cap","timeout"),event
        assert event["overrun_ms"]>=0,event
        assert 0<=event["defer_ms"]<=a2_result["timing_v1"]["queue_ms"]+1e-6,(event,a2_result["timing_v1"])
        assert a2_end<a1_end,"follow-up waited without bound for the long parent"
        state=idle()
        assert state["prefix_defer_over_cap"]+state["prefix_defer_timeout"]>=1,state
    print("long-parent bound passed: over_cap/timeout completed without unbounded wait",flush=True)


if __name__=="__main__":
    check_startup_validation()
    check_default_off()
    check_deferred_hit()
    check_long_parent()
