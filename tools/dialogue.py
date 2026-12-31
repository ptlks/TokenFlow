"""Replay public, reviewed OASST1 root prompts without exporting text."""
import argparse
import gzip
import hashlib
import http.client
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare import instance, metrics, PORT

DIGEST = "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c"
SEED = 202612
LIMIT = 48


def read_groups(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("OASST1 checksum mismatch")
    groups = {"en":[], "zh":[]}
    seen = set()
    with gzip.open(path) as source:
        for line in source:
            row = json.loads(line)
            if row["role"] != "prompter" or row.get("parent_id") or row["lang"] not in groups:
                continue
            if not row["review_result"] or row["deleted"] or row["synthetic"]:
                continue
            if any(row["labels"].get(label,{}).get("value",1)>0 for label in
                   ("pii","spam","not_appropriate","hate_speech","sexual_content","violence")):
                continue
            text = row["text"]
            if not text.strip() or text in seen or len(text.encode()) > 7500 or "\0" in text:
                continue
            seen.add(text)
            groups[row["lang"]].append((row["message_id"], row["lang"], text))
    return groups


def split(groups, *, holdout_seed=None):
    rng = random.Random(SEED)
    rows = rng.sample(groups["zh"],72)+rng.sample(groups["en"],72)
    if holdout_seed is not None:
        excluded = {row[0] for row in rows}
        rng = random.Random(holdout_seed)
        rows = [item for lang in ("zh", "en") for item in rng.sample(
            [r for r in groups[lang] if r[0] not in excluded and len(r[2].encode()) <= 1024], 72)]
    warm, test = rows[:12]+rows[72:84], rows[12:72]+rows[84:]
    rng.shuffle(test)
    return warm, test


def select(path, *, holdout_seed=None):
    return split(read_groups(path),holdout_seed=holdout_seed)


def request(item, index, target, limit, *, measure_chunks=False,cache_key=None,verify_output=False):
    uid, lang, text = item
    turns = [text] if isinstance(text,str) else text
    messages = [{"role":"assistant" if i%2 else "user","content":s} for i,s in enumerate(turns)]
    body={"stream":True,"messages":messages,"max_tokens":limit}
    if cache_key is not None:
        body["prompt_cache_key"]=cache_key
    digest=hashlib.sha256() if verify_output else None
    payload = json.dumps(body,ensure_ascii=False).encode()
    conn = None
    time.sleep(max(0,target-time.monotonic()))
    sent = time.monotonic()
    record = {"id":uid,"index":index,"lang":lang,"lag_ms":(sent-target)*1000}
    if measure_chunks:
        record["chunks_ms"]=[]
    first = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
        conn.request("POST","/v1/chat/completions",payload,{"Content-Type":"application/json"})
        response = conn.getresponse()
        record["status"] = response.status
        if response.status != 200:
            record["ok"] = False
            if response.status == 429:
                detail = json.load(response)
                record["outcome"] = detail.get("reason", "http_429")
                for key in ("reason","max_queue_ms","wait_ms","predicted_wait_ms",
                            "review_at_ms","reviewed_wait_ms","expired_draws","draws","scenario_us","trace_id"):
                    if key in detail:
                        record[key] = detail[key]
            else:
                record["outcome"] = "http_error"
            return record
        done = False
        for line in response:
            if line.strip()==b"data: [DONE]":
                done = True
                break
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                record["error"] = str(chunk["error"])
                record["outcome"] = "server_timeout" if chunk["error"] == "timeout" else "stream_error"
                break
            choice = chunk["choices"][0]
            content = choice.get("delta", {}).get("content")
            if content:
                now=time.monotonic()
                if first is None:
                    first = now
                    record["ttft_ms"] = (first-sent)*1000
                if measure_chunks:
                    record["chunks_ms"].append(round((now-sent)*1000,6))
                if digest is not None:
                    digest.update(content.encode())
            if "tokenflow" in chunk:
                record.update(chunk["tokenflow"])
                record["finish"] = choice["finish_reason"]
        record["ok"] = done and first is not None and "tokens" in record
        if not record["ok"]:
            record.setdefault("outcome", "incomplete_stream")
    except (OSError, http.client.HTTPException) as exc:
        record.update(ok=False, outcome="transport_error", error=type(exc).__name__)
    except ValueError as exc:
        outcome = "http_429" if record.get("status") == 429 else "incomplete_stream"
        record.update(ok=False, outcome=outcome, error=type(exc).__name__)
    finally:
        record["e2e_ms"] = (time.monotonic()-sent)*1000
        if conn is not None:
            try:
                conn.close()
            except (OSError, http.client.HTTPException) as exc:
                # Keep any more specific failure from the response.
                if "outcome" not in record:
                    record.update(ok=False, outcome="transport_error", error=type(exc).__name__)
    if digest is not None:
        record["output_sha256"]=digest.hexdigest()
    return record


def burst(pool, items, offset, limit, gap_ms=0):
    limits = [limit] * len(items) if isinstance(limit, int) else limit
    if len(limits) != len(items):
        raise ValueError("each prompt needs one output limit")
    before = metrics()
    start = time.monotonic()+0.08
    jobs = [pool.submit(request,item,offset+index,start+index*gap_ms/1000,limits[index])
            for index,item in enumerate(items)]
    samples = [job.result() for job in jobs]
    for _ in range(200):
        after = metrics()
        if not (after["outstanding"] or after["reserved"] or after["active"]):
            break
        time.sleep(.01)
    else:
        raise RuntimeError("KV or queue was not drained")
    sent = [i*gap_ms+row["lag_ms"] for i,row in enumerate(samples)]
    elapsed = max(t+row["e2e_ms"] for t,row in zip(sent,samples)) - min(sent)
    return {"samples":samples,"duration_ms":elapsed,
            "counts":{key:after[key]-before[key] for key in
                      ("tokens","completed","rejected","cancelled","opportunities","bypasses",
                       "steps","blocked","calibrated","reorders")},"peak":after["peak"]}


def measure(policy, warm, test, limit):
    suffix = "" if limit == LIMIT else f"-{limit}"
    path = Path("build",f"oasst-{policy}{suffix}.jsonl")
    with instance(policy), ThreadPoolExecutor(24) as pool, path.open("w") as output:
        for offset in range(0,len(warm),8):
            result = burst(pool,warm[offset:offset+8],offset,limit)
            if result["counts"]["completed"] != 8:
                raise RuntimeError("warm-up failed")
        for width in [8,24]:
            for offset in range(0,len(test),width):
                result = burst(pool,test[offset:offset+width],offset,limit)
                row = {"policy":policy,"width":width,"offset":offset,"limit":limit,**result}
                print(json.dumps(row),file=output,flush=True)
                print(policy,width,offset,result["counts"]["completed"],round(result["duration_ms"]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,choices=[48,256],default=LIMIT)
    parser.add_argument("--policies",nargs="+",choices=["fcfs","sjf","hrrn","fit","bounded","cooldown","guarded","fixed","adaptive","adaptive-cap"],
                        default=["fcfs","cooldown","sjf"])
    args = parser.parse_args()
    warm, test = select(Path(".local/oasst.gz"))
    for policy in args.policies:
        measure(policy,warm,test,args.limit)
