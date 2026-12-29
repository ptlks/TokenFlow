"""Measure two local servers with one HTTP client. No questions or replies in the trace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import socket
import shutil
import subprocess
import time

from dialogue import LIMIT, select

PORT = 18099
HOST = "127.0.0.1"
GAP_MS = 5
CONFIG = {"model": "Qwen2.5-3B-Instruct-Q4_K_M", "build": "b13689",
          "slots": 4, "context": 8192, "batch": 256, "limit": LIMIT, "gap_ms": GAP_MS}
ORDERS = (("native", "fcfs"), ("fcfs", "native"))


@contextmanager
def server(name, log):
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind((HOST, PORT))
    command = (["bash", "tools/native.sh", str(PORT)] if name == "native" else
               ["bash", "tools/serve.sh", str(PORT), "fcfs", "8192"])
    with log.open("w") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=out)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited at startup, see {log}")
                conn = http.client.HTTPConnection(HOST, PORT, timeout=2)
                try:
                    conn.request("GET", "/health" if name == "native" else "/metrics")
                    response = conn.getresponse()
                    if response.status == 200:
                        status = json.load(response)
                        if (status.get("status") == "ok" if name == "native"
                                else status.get("kv_budget") == CONFIG["context"]):
                            break
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    conn.close()
                time.sleep(.25)
            else:
                raise TimeoutError(f"{name} not ready, see {log}")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def read_events(lines, sent, limit):
    first = reason = usage = None
    details = {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = time.monotonic()
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise ValueError("error event")
        if chunk.get("usage"):
            if usage is not None:
                raise ValueError("duplicate usage")
            usage = chunk["usage"]
        for choice in chunk["choices"]:
            if choice["delta"].get("content") and first is None:
                first = time.monotonic()
            if choice.get("finish_reason"):
                reason = choice["finish_reason"]
        if "tokenflow" in chunk:
            details = chunk["tokenflow"]
    else:
        raise ValueError("stream ended without DONE")
    if first is None or reason not in ("length", "stop") or not usage:
        raise ValueError("missing content, finish reason or usage")
    prompt, sampled = usage["prompt_tokens"], usage["completion_tokens"]
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError("unexpected prefix reuse")
    if (prompt <= 0 or not 1 <= sampled <= limit or sampled + prompt != usage["total_tokens"]
            or (reason == "length" and sampled != limit)):
        raise ValueError("bad token counters")
    if details and (prompt != details["prompt"] or sampled != details["tokens"] + (reason == "stop")):
        raise ValueError("TokenFlow counters disagree")
    return {"prompt": prompt, "sampled": sampled, "finish": reason,
            "ttft_ms": round(1000*(first-sent), 3), "e2e_ms": round(1000*(done-sent), 3)}


def request(item, target):
    uid, lang, text = item
    body = json.dumps({"messages": [{"role": "user", "content": text}], "stream": True,
                       "stream_options": {"include_usage": True}, "temperature": 0,
                       "max_tokens": LIMIT}, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=90)
    try:
        time.sleep(max(0, target-time.monotonic()))
        sent = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200 or not res.getheader("Content-Type", "").startswith("text/event-stream"):
            raise RuntimeError(f"bad response: HTTP {res.status}")
        return {"id": uid, "lang": lang, "lag_ms": round((sent-target)*1000, 3),
                **read_events(res, sent, LIMIT)}
    finally:
        conn.close()


def burst(pool, items):
    start = time.monotonic() + .10
    jobs = [pool.submit(request, item, start+i*GAP_MS/1000) for i, item in enumerate(items)]
    return [job.result() for job in jobs]


def device():
    """Outside timed bursts. GPU-wide values include other processes."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None
    fields = "name,driver_version,memory.used,temperature.gpu"
    info = subprocess.run([tool, "--query-gpu="+fields, "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=10)
    if info.returncode or not info.stdout.strip():
        return None
    values = info.stdout.splitlines()[0].split(", ")
    return dict(zip(fields.split(","), values))


def measure(directory):
    warm, test = select(Path(".local/oasst.gz"))
    with Path(".local/qwen.gguf").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d":
            raise ValueError("unexpected model")
    directory.mkdir(parents=True, exist_ok=True)
    trace = directory / "serving.jsonl"
    with trace.open("x") as out:
        for run, order in enumerate(ORDERS, 1):
            for name in order:
                log = directory / f"{name}-{run}.log"
                before = device()
                print("starting", run, name, before, flush=True)
                with server(name, log), ThreadPoolExecutor(24) as pool:
                    burst(pool, warm)
                    loaded = device()
                    for width in ((8, 24) if run == 1 else (24, 8)):
                        for offset in range(0, len(test), width):
                            samples = burst(pool, test[offset:offset+width])
                            row = dict(run=run, engine=name, width=width, offset=offset,
                                       config=CONFIG, samples=samples, before=before, loaded=loaded)
                            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                        print(run, name, width, len(test), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="new output directory under build/")
    measure(parser.parse_args().directory)
