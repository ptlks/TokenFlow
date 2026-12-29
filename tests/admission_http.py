"""GPU integration. Force a KV bottleneck even with free sequence slots."""
import http.client
import json
from pathlib import Path
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from compare import PORT, instance, metrics
from dialogue import request

LIMIT = 450


def wait_until(condition):
    deadline = monotonic()+10
    while monotonic()<deadline:
        snapshot = metrics()
        if condition(snapshot):
            return snapshot
        sleep(.01)
    raise AssertionError(snapshot)


def send(limit):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    body = {"messages":[{"role":"user","content":"Count from 1 to 999, listing every number."}],
            "max_tokens":limit,"stream":True}
    conn.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
    return conn


def check(mode):
    predictive = mode in ("predict","consensus")
    with instance("adaptive",512,max_queue_ms=LIMIT,admission=mode):
        state = metrics()
        assert state["admission"]==mode and state["max_queue_ms"]==LIMIT
        assert state["recent"]["count"] == 0
        # Leave KV for fewer than 192 tokens. Three extra slots cannot help.
        blocker = send(384)
        stream = blocker.getresponse()
        try:
            assert stream.status==200 and stream.readline().startswith(b": accepted")
            wait_until(lambda s:s["active"]==1 and s["reserved"]>320)
            if not predictive:
                abandoned = send(192)
                try:
                    wait_until(lambda s:s["queued"]==1)
                finally:
                    abandoned.close()
                wait_until(lambda s:s["cancelled"]==1 and s["queued"]==0)
            probe = send(192)
            try:
                reply = probe.getresponse()
                assert reply.status==429 and "application/json" in reply.getheader("Content-Type")
                result = json.load(reply)
                assert result["max_queue_ms"]==LIMIT
                if mode in ("risk-shadow","consensus"):
                    assert result["expired_draws"]==result["draws"]==32 and result["scenario_us"]>=0
                if predictive:
                    assert result["reason"]=="queue_predicted" and result["predicted_wait_ms"]>=LIMIT
                else:
                    assert result["reason"]=="queue_expired" and result["wait_ms"]>=LIMIT
                    assert ("predicted_wait_ms" in result)==(mode in ("shadow","risk-shadow"))
                    if mode=="shadow" and "review_at_ms" in result:
                        assert LIMIT/2 <= result["review_at_ms"] < LIMIT
                        assert result["reviewed_wait_ms"] >= result["review_at_ms"]
            finally:
                probe.close()
            s = metrics()
            assert s["active"]==1 and s["queued"]==0 and s["recent"]["count"]==0
            assert s["rejected"]==s[result["reason"]]==1
        finally:
            stream.close()
            blocker.close()
        empty = wait_until(lambda s:s["outstanding"]==0)
        assert empty["positions"]==empty["reserved"]==empty["active"]==0
        assert empty["cancelled"]==(1 if predictive else 2)
        r = request(("probe","en","Answer only with 42."),0,monotonic(),16)
        assert r["ok"] and r["wait_ms"]<LIMIT
        assert ("predicted_wait_ms" in r)==(mode!="expire")
        assert ("draws" in r)==(mode=="risk-shadow")
        if mode=="risk-shadow":
            assert r["expired_draws"]==0
        final = wait_until(lambda s:s["outstanding"]==0)
        assert final["completed"]==1 and final["recent"]["count"]==1
        print(mode,result["reason"],round(result["wait_ms"],1),"ms, disconnect and reuse passed",flush=True)


if __name__=="__main__":
    for mode in ("expire","predict","shadow","risk-shadow","consensus"):
        check(mode)
