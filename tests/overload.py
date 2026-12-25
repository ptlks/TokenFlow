import http.client
import json
import sys
import time
from collections import Counter

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8097
clients = [http.client.HTTPConnection("127.0.0.1",port,timeout=15) for _ in range(40)]
payload = json.dumps({"stream":True, "max_tokens":512,
                      "messages":[{"role":"user","content":" x"*1000+"\nCount to 1000."}]})


def metrics():
    conn = http.client.HTTPConnection("127.0.0.1",port,timeout=5)
    try:
        conn.request("GET","/metrics")
        return json.load(conn.getresponse())
    finally:
        conn.close()


before = metrics()
assert not before["outstanding"], before
responses = []
try:
    for client in clients:
        client.request("POST","/v1/chat/completions",payload,{"Content-Type":"application/json"})
    for client in clients:
        responses.append(client.getresponse())
    counts = Counter(response.status for response in responses)
    assert counts == {200:32,429:8}, counts
finally:
    for response in responses:
        response.close()
    for client in clients:
        client.close()
for _ in range(200):
    after = metrics()
    if not (after["outstanding"] or after["reserved"] or after["active"]):
        break
    time.sleep(0.05)
assert after["cancelled"]-before["cancelled"] == 32, after
assert after["rejected"]-before["rejected"] == 8, after
assert not (after["outstanding"] or after["reserved"] or after["active"]), after
print(json.dumps({"http":dict(counts),"after_disconnect":after}))
