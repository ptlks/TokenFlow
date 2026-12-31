"""Local HTTP burst check. Run from the TokenFlow root after building."""
import concurrent.futures
from contextlib import contextmanager, ExitStack
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PORT = 18098
POLICIES = sys.argv[1:] or ["fcfs", "fit", "guarded"]


def metrics():
    client = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
    try:
        client.request("GET", "/metrics")
        return json.load(client.getresponse())
    finally:
        client.close()


def wait_idle(timeout=5.0):
    # The client can receive [DONE] just before the worker retires the job.
    deadline = time.monotonic() + timeout
    while True:
        stats = metrics()
        if stats["reserved"] == stats["active"] == stats["outstanding"] == 0:
            return stats
        if time.monotonic() >= deadline:
            raise TimeoutError(f"server did not drain within {timeout}s: {stats}")
        time.sleep(.01)


def stream(index, count, start, instruction="Count from 1 to 100.", limit=64):
    body = json.dumps({"stream": True, "messages": [{"role":"user",
                       "content":" x"*count + "\n"+instruction}], "max_tokens":limit})
    client = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    scheduled = start+index*0.025
    time.sleep(max(0, scheduled-time.monotonic()))
    sent = time.monotonic()
    first = None
    stats = {}
    try:
        client.request("POST","/v1/chat/completions",body,{"Content-Type":"application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read())
        for line in response:
            if line.strip() == b"data: [DONE]" and first:
                return {**stats,"index":index, "repeat":count, "lag_ms":round(1000*(sent-scheduled),2),
                        "ttft_ms":round(1000*(first-sent),2),
                        "e2e_ms":round(1000*(time.monotonic()-sent),2)}
            if line.startswith(b"data: "):
                obj = json.loads(line[6:])
                if "error" in obj:
                    raise RuntimeError(obj["error"])
                if "tokenflow" in obj:
                    stats = obj["tokenflow"]
                if obj["choices"][0]["delta"]["content"] and not first:
                    first = time.monotonic()
        raise RuntimeError("incomplete response")
    finally:
        client.close()


@contextmanager
def instance(policy, budget=8192, *, max_queue_ms=0, admission="", trace=None,
             profile=None, slots=4, engine_slots=None, step_tokens=0, prefill_test="",chunk_tokens=64,
             prefix_tokens=0,prefix_slots=None,prefix_align=True,request_timing=False,
             prefix_defer_ms=0,prefix_defer_v2=False,prefix_generated=False,
             prefix_evict="lru"):
    if trace is not None and profile is not None:
        raise ValueError("select just one event stream")
    try:
        metrics()
    except ConnectionRefusedError:
        pass
    else:
        raise RuntimeError("benchmark port is busy")
    with ExitStack() as files:
        log = files.enter_context(Path("build", f"compare-{policy}.log").open("w"))
        stream = trace if trace is not None else profile
        output = files.enter_context(stream.open("x")) if stream is not None else log
        env = dict(os.environ,TOKENFLOW_TRACE=str(int(trace is not None)),
                   TOKENFLOW_STEP_TOKENS=str(step_tokens),TOKENFLOW_CHUNK_TOKENS=str(chunk_tokens),
                   TOKENFLOW_TIMING=str(int(request_timing)),
                   TOKENFLOW_PREFIX_TOKENS=str(prefix_tokens),
                   TOKENFLOW_PREFIX_ALIGN=str(int(prefix_align)),
                   TOKENFLOW_PREFIX_SLOTS=str(slots if prefix_slots is None else prefix_slots),
                   TOKENFLOW_PREFIX_DEFER_MS=str(prefix_defer_ms),
                   TOKENFLOW_PREFIX_DEFER_V2=str(int(prefix_defer_v2)),
                   TOKENFLOW_PREFIX_GENERATED=str(int(prefix_generated)),
                   TOKENFLOW_PREFIX_EVICT=str(prefix_evict),
                   TOKENFLOW_PREFILL_TEST=prefill_test,
                   TOKENFLOW_PROFILE=str(int(profile is not None)),TOKENFLOW_SLOTS=str(slots),
                   TOKENFLOW_ENGINE_SLOTS=str(engine_slots if engine_slots is not None else max(slots,4)))
        server = subprocess.Popen(["bash","tools/serve.sh",str(PORT),policy,str(budget),
                                   str(max_queue_ms),admission],stdout=output,stderr=log,env=env)
        try:
            for _ in range(360):
                if server.poll() is not None:
                    raise RuntimeError(f"server failed: {log.name}")
                try:
                    metrics()
                    break
                except (OSError, http.client.HTTPException):
                    time.sleep(0.5)
            else:
                raise TimeoutError("server startup")
            yield
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                code = server.wait()
                print(json.dumps({"level":"warning", "event":"server_shutdown_timeout",
                                  "policy":policy, "forced_kill":True, "exit_code":code}),
                      file=sys.stderr, flush=True)


def run(policy):
    with instance(policy):
        subprocess.run([sys.executable,"tests/http_smoke.py",str(PORT)],check=True)
        initial = metrics()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            start = time.monotonic()+0.15
            tasks = [pool.submit(stream,index,count,start)
                     for index,count in enumerate([3900,1900,3300,900])]
            samples = [task.result() for task in tasks]
        final = wait_idle()
        assert final["completed"] == initial["completed"]+4
        if policy == "guarded":
            subprocess.run([sys.executable,"tests/overload.py",str(PORT)],check=True)
        return {"policy":policy,"samples":samples,
                "delta":{key:final[key]-initial[key] for key in
                         ["tokens","steps","bypasses","opportunities","blocked","calibrated"]}}


if __name__ == "__main__":
    with Path("build/compare.jsonl").open("w") as output:
        for name in POLICIES:
            summary = json.dumps(run(name))
            print(summary,flush=True)
            print(summary,file=output,flush=True)
