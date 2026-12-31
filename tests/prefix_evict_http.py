"""Real-GPU HTTP acceptance checks for Phase 3 prefix eviction policies.

Run after building on the GPU host:
    python3 tests/prefix_evict_http.py

Only standard-library modules are used (via tools/compare.py). No prompt text
or model reply text is written to stdout or any file.
"""
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare import PORT, instance, metrics


SLOTS = 1
ENGINE_SLOTS = 4
PREFIX_SLOTS = 4
PREFIX_TOKENS = 1024
CHUNK_TOKENS = 64
POLICIES = ("lru", "freq", "density", "decay")
HOT_MAX_TOKENS = 8
LONG_MAX_TOKENS = 160
SHIFT_MAX_TOKENS = 8
SHIFT_B_ROUNDS = 2


def rejected(env):
    run_env = dict(os.environ)
    for key in list(run_env):
        if key.startswith("TOKENFLOW_"):
            del run_env[key]
    run_env.update(env)
    started = time.monotonic()
    proc = subprocess.run(
        ["bash", "tools/serve.sh", str(PORT), "fcfs", "8192"],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.monotonic() - started
    assert proc.returncode != 0, (env, proc.returncode, proc.stdout, proc.stderr)
    assert proc.stderr.strip(), "missing startup error message"
    assert elapsed < 10, ("startup validation exceeded model-free bound", env, elapsed)


def check_startup_validation():
    base = {"TOKENFLOW_SLOTS": str(SLOTS), "TOKENFLOW_ENGINE_SLOTS": str(ENGINE_SLOTS)}
    rejected(
        {
            **base,
            "TOKENFLOW_PREFIX_TOKENS": str(PREFIX_TOKENS),
            "TOKENFLOW_PREFIX_EVICT": "magic",
        }
    )
    rejected(
        {
            **base,
            "TOKENFLOW_PREFIX_TOKENS": "0",
            "TOKENFLOW_PREFIX_EVICT": "density",
        }
    )
    rejected(
        {
            **base,
            "TOKENFLOW_PREFIX_TOKENS": "0",
            "TOKENFLOW_PREFIX_EVICT": "decay",
        }
    )
    print(
        "startup validation passed: evict=magic rejected; "
        "evict=density and evict=decay reject prefix_tokens=0",
        flush=True,
    )


def wait_until(condition, timeout=30):
    deadline = time.monotonic() + timeout
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if condition(state):
            return state
        time.sleep(0.005)
    raise AssertionError(state)


def idle():
    state = wait_until(
        lambda s: not any(
            s[k]
            for k in (
                "active",
                "queued",
                "outstanding",
                "positions",
                "reserved",
                "pending_frames",
                "pending_bytes",
                "prefix_defer_active",
            )
        ),
        timeout=30,
    )
    assert (
        state["outstanding"]
        == state["active"]
        == state["reserved"]
        == state["prefix_defer_active"]
        == 0
    ), state
    return state


def chat(messages, max_tokens, cache_key=None):
    """Return a metrics record; response text is never logged."""
    body = {"stream": True, "messages": messages, "max_tokens": max_tokens}
    if cache_key is not None:
        body["prompt_cache_key"] = cache_key
    payload = json.dumps(body, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    sent = time.monotonic()
    record = {"ok": False}
    digest = hashlib.sha256()
    first = None
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            payload,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        record["status"] = response.status
        if response.status != 200:
            detail = response.read(4096)
            try:
                record["error"] = json.loads(detail).get("error", "http error")
            except ValueError:
                record["error"] = "http error"
            return record
        for line in response:
            if line.strip() == b"data: [DONE]":
                record["ok"] = first is not None and "tokens" in record
                break
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                record["error"] = str(chunk["error"])
                break
            choice = chunk["choices"][0]
            content = choice["delta"]["content"]
            if content:
                now = time.monotonic()
                if first is None:
                    first = now
                    record["ttft_ms"] = (first - sent) * 1000
                digest.update(content.encode())
            if "tokenflow" in chunk:
                record.update(chunk["tokenflow"])
                record["finish"] = choice["finish_reason"]
        else:
            record["error"] = "incomplete response"
    except (OSError, http.client.HTTPException, ValueError) as error:
        record["error"] = type(error).__name__
    finally:
        record["e2e_ms"] = (time.monotonic() - sent) * 1000
        conn.close()
    record["output_sha256"] = digest.hexdigest()
    return record


def check_record(record, label):
    assert record.get("ok") is True, (
        label,
        record.get("status"),
        record.get("error"),
    )
    assert record.get("status") == 200, (label, record.get("status"))
    assert record.get("finish") in ("stop", "length"), (label, record.get("finish"))
    prompt = record.get("prompt")
    tokens = record.get("tokens")
    reused = record.get("reused_prompt_tokens", -1)
    assert type(prompt) is int and prompt > 0, (label, prompt)
    assert type(tokens) is int and tokens >= 1, (label, tokens)
    assert type(reused) is int and 0 <= reused < prompt, (label, reused, prompt)
    ttft = record.get("ttft_ms")
    assert (
        isinstance(ttft, (int, float)) and math.isfinite(ttft) and ttft >= 0
    ), (label, ttft)
    timing = record.get("timing_v1")
    if isinstance(timing, dict):
        assert timing.get("prefill_tokens") == prompt - reused, (
            label,
            timing.get("prefill_tokens"),
            prompt - reused,
        )
    return reused


def hot_messages(index):
    filler = " h" * 160
    return [
        {
            "role": "user",
            "content": (
                filler
                + f"\nSession H{index}: What is {12 + index} + {30 + index}? "
                "Output only the number."
            ),
        }
    ]


def long_messages():
    return [
        {
            "role": "user",
            "content": (
                " l" * 720
                + "\nList the integers from 1 to 200 in order, separated by "
                "commas. Output only the numbers."
            ),
        }
    ]


def shift_messages(group, index):
    filler = (" a" if group == "A" else " b") * 160
    return [
        {
            "role": "user",
            "content": (
                filler
                + f"\nShift {group}{index}: What is {40 + index} + "
                f"{60 + index}? Output only the number."
            ),
        }
    ]


def run_policy(policy):
    label = f"prefix_evict={policy}"
    with instance(
        "fcfs",
        slots=SLOTS,
        engine_slots=ENGINE_SLOTS,
        prefix_slots=PREFIX_SLOTS,
        prefix_tokens=PREFIX_TOKENS,
        prefix_generated=True,
        prefix_evict=policy,
        chunk_tokens=CHUNK_TOKENS,
        request_timing=True,
    ):
        state = idle()
        assert state.get("prefix_evict") == policy, (
            label,
            state.get("prefix_evict"),
        )
        assert state["prefix_limit"] == PREFIX_TOKENS, (label, state)
        assert state["prefix_slots"] == PREFIX_SLOTS, (label, state)
        assert state["prefix_generated"] is True, (label, state)
        assert state["prefix_fallbacks"] == 0, (label, state)
        start_evictions = state["prefix_evictions"]
        keys = tuple(f"H{index}" for index in range(1, 4))

        # Build each hot session and complete at least one reuse hit.
        pre_reused = {}
        for index, key in enumerate(keys, 1):
            messages = hot_messages(index)
            before = idle()
            cold = chat(messages, HOT_MAX_TOKENS, key)
            cold_reused = check_record(cold, f"{label}/{key}/cold")
            after_cold = idle()
            assert after_cold["prefix_fallbacks"] == 0, (label, key, after_cold)
            assert after_cold["idle_prefix_tokens"] <= PREFIX_TOKENS, (
                label,
                key,
                after_cold,
            )
            assert after_cold["prefix_lookups"] == before["prefix_lookups"] + 1
            assert after_cold["prefix_hits"] == before["prefix_hits"] + int(
                cold_reused > 0
            )

            before_hit = idle()
            warm = chat(messages, HOT_MAX_TOKENS, key)
            reused = check_record(warm, f"{label}/{key}/warm")
            after_hit = idle()
            assert reused > 0, (label, key, "second access did not reuse prefix")
            assert after_hit["prefix_fallbacks"] == 0, (label, key, after_hit)
            assert after_hit["idle_prefix_tokens"] <= PREFIX_TOKENS, (
                label,
                key,
                after_hit,
            )
            assert after_hit["prefix_lookups"] == before_hit["prefix_lookups"] + 1
            assert after_hit["prefix_hits"] == before_hit["prefix_hits"] + 1
            assert (
                after_hit["reused_prompt_tokens"]
                - before_hit["reused_prompt_tokens"]
                == reused
            ), (label, key)
            pre_reused[key] = reused

        # One-shot long-answer session pushes retained idle KV over 1024.
        before_long = idle()
        long_record = chat(long_messages(), LONG_MAX_TOKENS, "L1")
        check_record(long_record, f"{label}/L1")
        after_long = idle()
        assert after_long["prefix_fallbacks"] == 0, (label, "L1", after_long)
        assert after_long["idle_prefix_tokens"] <= PREFIX_TOKENS, (
            label,
            "L1",
            after_long,
        )
        assert after_long["prefix_evictions"] > before_long["prefix_evictions"], (
            label,
            "long one-shot did not trigger eviction",
            before_long["prefix_evictions"],
            after_long["prefix_evictions"],
            after_long["idle_prefix_tokens"],
        )
        evictions_after_long = (
            after_long["prefix_evictions"] - before_long["prefix_evictions"]
        )

        # Revisit H1/H2/H3 and measure post-interference reuse.
        post_reused = {}
        for index, key in enumerate(keys, 1):
            before_visit = idle()
            record = chat(hot_messages(index), HOT_MAX_TOKENS, key)
            reused = check_record(record, f"{label}/{key}/post")
            after_visit = idle()
            assert after_visit["prefix_fallbacks"] == 0, (
                label,
                key,
                "post",
                after_visit,
            )
            assert after_visit["idle_prefix_tokens"] <= PREFIX_TOKENS, (
                label,
                key,
                "post",
                after_visit,
            )
            assert after_visit["prefix_lookups"] == before_visit["prefix_lookups"] + 1
            assert after_visit["prefix_hits"] == before_visit["prefix_hits"] + int(
                reused > 0
            )
            post_reused[key] = reused

        final = idle()
        assert final["prefix_fallbacks"] == 0, (label, final)
        assert final["idle_prefix_tokens"] <= PREFIX_TOKENS, (label, final)
        result = {
            "pre_reused": pre_reused,
            "post_reused": post_reused,
            "post_reused_total": sum(post_reused.values()),
            "evictions_total": final["prefix_evictions"] - start_evictions,
            "evictions_after_long": evictions_after_long,
            "idle_prefix_tokens_final": final["idle_prefix_tokens"],
            "prefix_fallbacks": final["prefix_fallbacks"],
        }
        print(
            f"{policy}: H1/H2/H3 pre_reused={pre_reused} "
            f"post_reused={post_reused} post_total={result['post_reused_total']} "
            f"evictions_total={result['evictions_total']} "
            f"evictions_after_long={evictions_after_long} "
            f"idle_prefix_tokens={final['idle_prefix_tokens']}",
            flush=True,
        )
        return result


def run_hotspot_shift_smoke(policy="decay"):
    """Lightweight real-machine hotspot-shift smoke check for one policy."""
    label = f"hotspot_shift_smoke={policy}"
    with instance(
        "fcfs",
        slots=SLOTS,
        engine_slots=ENGINE_SLOTS,
        prefix_slots=PREFIX_SLOTS,
        prefix_tokens=PREFIX_TOKENS,
        prefix_generated=True,
        prefix_evict=policy,
        chunk_tokens=CHUNK_TOKENS,
        request_timing=True,
    ):
        state = idle()
        assert state.get("prefix_evict") == policy, (
            label,
            state.get("prefix_evict"),
        )
        assert state["prefix_limit"] == PREFIX_TOKENS, (label, state)
        assert state["prefix_slots"] == PREFIX_SLOTS, (label, state)
        assert state["prefix_generated"] is True, (label, state)
        assert state["prefix_fallbacks"] == 0, (label, state)
        start_evictions = state["prefix_evictions"]

        # Build hot group A, then shift the hot set to group B.
        for index in range(1, 4):
            key = f"A{index}"
            cold = chat(shift_messages("A", index), SHIFT_MAX_TOKENS, key)
            check_record(cold, f"{label}/{key}/cold")
            warm = chat(shift_messages("A", index), SHIFT_MAX_TOKENS, key)
            reused = check_record(warm, f"{label}/{key}/warm")
            assert reused > 0, (label, key, "group A second access did not reuse prefix")
            after = idle()
            assert after["prefix_fallbacks"] == 0, (label, key, after)
            assert after["idle_prefix_tokens"] <= PREFIX_TOKENS, (label, key, after)

        post_shift_reused = {}
        for round_index in range(1, SHIFT_B_ROUNDS + 1):
            for index in range(1, 4):
                key = f"B{index}"
                record = chat(
                    shift_messages("B", index),
                    SHIFT_MAX_TOKENS,
                    key,
                )
                reused = check_record(
                    record,
                    f"{label}/{key}/round{round_index}",
                )
                if round_index == SHIFT_B_ROUNDS:
                    post_shift_reused[key] = reused
                after = idle()
                assert after["prefix_fallbacks"] == 0, (
                    label,
                    key,
                    round_index,
                    after,
                )
                assert after["idle_prefix_tokens"] <= PREFIX_TOKENS, (
                    label,
                    key,
                    round_index,
                    after,
                )
                assert after.get("prefix_evict") == policy, (
                    label,
                    key,
                    after.get("prefix_evict"),
                )

        final = idle()
        assert final["prefix_fallbacks"] == 0, (label, final)
        assert final["idle_prefix_tokens"] <= PREFIX_TOKENS, (label, final)
        post_shift_total = sum(post_shift_reused.values())
        assert post_shift_total > 0, (
            label,
            "bounded-window policy did not recover reuse after hotspot shift",
            post_shift_reused,
        )
        result = {
            "post_shift_reused": post_shift_reused,
            "post_shift_reused_total": post_shift_total,
            "evictions_total": final["prefix_evictions"] - start_evictions,
            "idle_prefix_tokens_final": final["idle_prefix_tokens"],
        }
        print(
            f"{label}: post_shift_reused={post_shift_reused} "
            f"post_shift_total={post_shift_total} "
            f"evictions_total={result['evictions_total']} "
            f"idle_prefix_tokens={final['idle_prefix_tokens']}",
            flush=True,
        )
        return result


def run():
    check_startup_validation()
    results = {policy: run_policy(policy) for policy in POLICIES}
    lru = results["lru"]["post_reused_total"]
    density = results["density"]["post_reused_total"]
    decay = results["decay"]["post_reused_total"]
    assert density >= lru, (
        "E2 density post-interference reuse below E0 lru in deterministic hot scenario",
        lru,
        density,
    )
    assert decay >= lru, (
        "E3 decay post-interference reuse below E0 lru in deterministic hot scenario",
        lru,
        decay,
    )
    shift = run_hotspot_shift_smoke("decay")
    print(
        "4-policy HTTP summary: "
        + ", ".join(
            f"{policy}: post_total={results[policy]['post_reused_total']} "
            f"evictions={results[policy]['evictions_total']}"
            for policy in POLICIES
        ),
        flush=True,
    )
    print(
        "prefix_evict HTTP checks passed: startup validation, /metrics prefix_evict, "
        "no fallbacks, idle<=1024, long one-shot triggers eviction, "
        f"post-reuse density({density}) >= lru({lru}), "
        f"decay({decay}) >= lru({lru}), "
        f"decay hotspot_shift smoke post_shift_total="
        f"{shift['post_shift_reused_total']}",
        flush=True,
    )


if __name__ == "__main__":
    run()
