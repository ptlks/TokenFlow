import concurrent.futures
import http.client
import json
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8097


def call(prompt, limit, expected=200, abort=False):
    client = http.client.HTTPConnection("127.0.0.1", PORT, timeout=90)
    body = {"messages": [{"role": "user", "content": prompt}], "stream": True, "max_tokens": limit}
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode(),
                       {"Content-Type": "application/json"})
        result = client.getresponse()
        assert result.status == expected, (result.status, result.read())
        if expected != 200:
            return
        assert result.getheader("Content-Type").startswith("text/event-stream")
        content = []
        reason = None
        request_id = None
        for line in result:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                assert reason in ("length", "stop")
                return request_id, "".join(content)
            data = json.loads(line[6:])
            request_id = request_id or data["id"]
            assert request_id == data["id"]
            choice = data["choices"][0]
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
        return json.load(conn.getresponse())
    finally:
        conn.close()


def idle():
    for _ in range(100):
        stats = metrics()
        if not (stats["active"] or stats["reserved"] or stats["outstanding"]):
            return stats
        time.sleep(0.05)
    raise AssertionError(stats)


initial = idle()
call("bad limit", 0, 400)
call(" hello" * 1800, 513, 400)
call("中" * 3900, 512, 413)
prompt = "用中文介绍成都的风景，至少写100个字。"
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    requests = [pool.submit(call, prompt, 32) for _ in range(8)]
    results = [future.result() for future in requests]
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
print(json.dumps({"sample":results[0][1], "after_reuse":answer[1], "metrics": last}, ensure_ascii=False))
