import concurrent.futures
import http.client
import json
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8097


def call(prompt, limit, expected=200, abort=False, usage=False):
    client = http.client.HTTPConnection("127.0.0.1", PORT, timeout=90)
    turns = prompt if isinstance(prompt,list) else [{"role":"user","content":prompt}]
    body = {"messages": turns, "stream": True, "max_tokens": limit}
    if usage:
        body["stream_options"] = {"include_usage":usage}
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode(),
                       {"Content-Type": "application/json"})
        result = client.getresponse()
        assert result.status == expected, (result.status, result.read())
        if expected != 200:
            return
        assert result.getheader("Content-Type").startswith("text/event-stream")
        content = []
        reason = stats = counts = None
        request_id = None
        for line in result:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                assert reason in ("length", "stop")
                assert (counts is not None) == bool(usage)
                return request_id, "".join(content)
            data = json.loads(line[6:])
            request_id = request_id or data["id"]
            assert request_id == data["id"]
            if "usage" in data:
                assert not data["choices"] and stats and counts is None
                counts = data["usage"]
                assert counts["prompt_tokens"] == stats["prompt"]
                assert counts["completion_tokens"] == stats["tokens"] + (reason=="stop")
                assert counts["total_tokens"] == stats["prompt"] + counts["completion_tokens"]
                continue
            choice = data["choices"][0]
            stats = data.get("tokenflow")
            content.append(choice["delta"]["content"])
            reason = choice["finish_reason"]
            if abort and any(content):
                return
        raise AssertionError("stream lost before [DONE]")
    finally:
        client.close()


def metrics():
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    try:
        conn.request("GET", "/metrics")
        s = json.load(conn.getresponse())
        assert 0 <= s["active"] <= s["slots"] == 4
        assert 0 <= s["positions"] <= s["reserved"] <= s["kv_budget"]
        assert 0 <= s["peak_positions"] <= s["peak_reserved"] <= s["kv_budget"]
        assert 0 <= s["queued"] == s["outstanding"] - s["active"]
        assert s["recent"]["count"] <= s["recent"]["window"] == 128
        return s
    finally:
        conn.close()


def idle():
    for _ in range(100):
        stats = metrics()
        if not (stats["active"] or stats["reserved"] or stats["outstanding"]):
            return stats
        time.sleep(0.05)
    raise AssertionError(stats)


page = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
try:
    page.request("GET", "/monitor")
    response = page.getresponse()
    assert response.status == 200 and "text/html" in response.getheader("Content-Type")
    assert 'fetch("/metrics"' in response.read().decode()
finally:
    page.close()

call([], 4, 400)
call([{"role":"assistant","content":"hi"}], 4, 400)
call([{"role":"user","content":"hi"}]*3, 4, 400)
call("hello", 4, 400, usage="yes")
call([{"role":"user","content":"Remember my number: 375."},
      {"role":"assistant","content":"OK."},
      {"role":"user","content":"What is my number? Reply only with digits."}], 16, usage=True)
call("Count from one to ten.", 1, usage=True)
initial = idle()
call("bad limit", 0, 400)
call(" hello" * 1800, 513, 400)
call("中" * 3900, 512, 413)
prompt = "用中文介绍成都的风景，至少写100个字。"
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    requests = [pool.submit(call, prompt, 32) for _ in range(8)]
    snapshots = []
    while not all(f.done() for f in requests):
        snapshots.append(metrics())
        time.sleep(0.02)
    results = [future.result() for future in requests]
assert any(s["positions"] > 0 and s["queued"] > 0 for s in snapshots)
assert len(set(item[0] for item in results)) == 8
assert all(item[1] and "\ufffd" not in item[1] for item in results)
call(prompt, 512, abort=True)
after = idle()
assert after["cancelled"] > initial["cancelled"] and after["peak"] >= 2, after
for _ in range(13):
    call("Answer only with 42.", 32)
answer = call("Answer only with the number: 17 + 25 = ?", 32)
assert "42" in answer[1], answer
last = idle()
assert last["calibrated"] > initial["calibrated"] and last["completed"] == initial["completed"]+22, last
assert last["positions"] == 0 and last["peak_positions"] > 0
assert last["recent"]["count"] == min(last["completed"], 128)
for key in ("wait_p95_ms", "service_p95_ms", "first_token_p95_ms", "tpot_p95_ms"):
    assert last["recent"][key] is not None and last["recent"][key] >= 0
if last["policy"].startswith("adaptive"):
    assert last["recent"]["max_skips"] <= 4
print(json.dumps({"sample":results[0][1], "after_reuse":answer[1], "metrics": last}, ensure_ascii=False))
