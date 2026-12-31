"""Real GPU acceptance checks for feature B (prefix_defer_v2 + step tokens).

Run from the TokenFlow root after building. No prompt or model output text is
written to stdout or to the server log; only metrics and event fields are
printed.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare import instance, metrics, PORT
from dialogue import request


IDLE_KEYS = (
    "active", "queued", "outstanding", "positions", "reserved",
    "pending_frames", "pending_bytes", "prefix_defer_active",
)
DEFER_EXIT_KEYS = (
    "prefix_defer_completed", "prefix_defer_timeout",
    "prefix_defer_cancelled", "prefix_defer_revised",
)


def wait_until(condition, timeout=30):
    deadline = time.monotonic() + timeout
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if condition(state):
            return state
        time.sleep(0.005)
    raise AssertionError(f"condition not met: {sanitized_metrics(state)}")


def sanitized_metrics(state):
    if not isinstance(state, dict):
        return state
    keys = (
        "active", "queued", "outstanding", "positions", "reserved",
        "prefix_defer_active", "prefix_deferred", "prefix_defer_ms",
        "prefix_defer_v2", "step_token_budget", "peak_step_tokens",
        "prefix_fallbacks", "prefix_lookups", "prefix_hits",
        "decode_tokens", "prefill_tokens", "steps", "tokens",
    )
    return {key: state[key] for key in keys if key in state}


def idle(timeout=30):
    state = wait_until(
        lambda s: not any(s[k] for k in IDLE_KEYS), timeout=timeout)
    assert (
        state["outstanding"] == state["active"] == state["reserved"]
        == state["prefix_defer_active"] == 0
    ), sanitized_metrics(state)
    return state


def check_defer_conservation(state):
    total = (
        state["prefix_defer_active"]
        + sum(state[key] for key in DEFER_EXIT_KEYS)
    )
    assert state["prefix_deferred"] == total, {
        "prefix_deferred": state["prefix_deferred"],
        "sum": total,
        **{key: state[key] for key in
           ("prefix_defer_active", *DEFER_EXIT_KEYS)},
    }


def clean_env(extra):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("TOKENFLOW_"):
            del env[key]
    env.update({key: str(value) for key, value in extra.items()})
    return env


def rejected(env, policy="fcfs", extra=()):
    started = time.monotonic()
    proc = subprocess.run(
        ["bash", "tools/serve.sh", str(PORT), policy, "8192", *extra],
        env=clean_env(env), capture_output=True, text=True, timeout=30,
    )
    elapsed = time.monotonic() - started
    assert proc.returncode != 0, (
        policy, proc.returncode, sanitized_env(env))
    assert proc.stderr.strip(), "missing startup error message"
    assert elapsed < 12, (
        "startup validation exceeded model-free bound", policy, elapsed)


def sanitized_env(env):
    # Only configuration knobs are allowed in diagnostics.
    return {key: value for key, value in env.items()
            if key.startswith("TOKENFLOW_")}


def check_startup_validation():
    base = {
        "TOKENFLOW_SLOTS": "4",
        "TOKENFLOW_ENGINE_SLOTS": "4",
        "TOKENFLOW_PREFIX_TOKENS": "4096",
        "TOKENFLOW_PREFIX_SLOTS": "4",
        "TOKENFLOW_PREFIX_GENERATED": "0",
        "TOKENFLOW_PREFIX_DEFER_MS": "300",
        "TOKENFLOW_STEP_TOKENS": "64",
        "TOKENFLOW_CHUNK_TOKENS": "64",
    }
    # V1 + shared step budget is rejected.
    rejected({**base, "TOKENFLOW_PREFIX_DEFER_V2": "0"}, policy="fcfs")
    # V2 + shared step budget is still FCFS-only.
    rejected({**base, "TOKENFLOW_PREFIX_DEFER_V2": "1"}, policy="adaptive")
    # V2 + shared step budget requires the fixed 64-token chunk.
    rejected({**base, "TOKENFLOW_PREFIX_DEFER_V2": "1",
              "TOKENFLOW_CHUNK_TOKENS": "31"}, policy="fcfs")

    with instance(
        "fcfs", slots=4, prefix_tokens=4096, step_tokens=64,
        chunk_tokens=64, prefix_defer_ms=300, prefix_defer_v2=True,
        prefix_generated=False,
    ):
        state = metrics()
        assert state["prefix_defer_v2"] is True, sanitized_metrics(state)
        assert state["step_token_budget"] == 64, sanitized_metrics(state)
        assert state["prefix_defer_ms"] == 300, sanitized_metrics(state)
        assert state["prefix_limit"] == 4096, sanitized_metrics(state)
        final = idle()
        check_defer_conservation(final)
    print(
        "step defer startup validation passed: v1+step, v2+step+adaptive, "
        "v2+step+chunk31 rejected; fcfs v2+step=64 started",
        flush=True,
    )


def max_sse_text_gap_ms(record):
    chunks = record.get("chunks_ms")
    if not isinstance(chunks, list) or len(chunks) < 2:
        return None
    gaps = [
        float(b) - float(a)
        for a, b in zip(chunks, chunks[1:])
        if isinstance(a, (int, float)) and isinstance(b, (int, float))
    ]
    return max(gaps) if gaps else None


def wait_parent_decoding(lookups_before, timeout=60):
    """Wait until A1 is active and has entered decode, using metric slopes.

    While A1 prefills, only the two background decoders advance, so each step
    adds two decode tokens. Once A1 decodes, each step adds three. With a
    baseline captured after A1 admission, decode_delta - 2 * step_delta is
    the number of steps A1 spent decoding.
    """
    deadline = time.monotonic() + timeout
    baseline = None
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if baseline is None:
            if state["active"] == 3 and state["prefix_lookups"] >= lookups_before + 1:
                baseline = (state["steps"], state["decode_tokens"])
        else:
            base_steps, base_decode = baseline
            steps = state["steps"] - base_steps
            decoded = state["decode_tokens"] - base_decode
            if steps >= 1 and decoded - 2 * steps >= 2:
                return state
        time.sleep(0.005)
    raise AssertionError(
        f"A1 did not enter decode phase: {sanitized_metrics(state)}")


def check_overlap_defer():
    background_prompt = (
        " b" * 180
        + "\nOutput a long comma-separated sequence of consecutive integers "
          "starting at 1. Continue until you are stopped. Output only numbers."
    )
    parent_prompt = (
        " p" * 900
        + "\nCount the integers from 1 to 300 in order, separated by commas. "
          "Output only the list."
    )
    followup_prompt = (
        parent_prompt
        + "\nRepeat that same list once more, in the same order. "
          "Output only the list."
    )

    with instance(
        "fcfs", slots=4, prefix_tokens=4096, step_tokens=64,
        chunk_tokens=64, prefix_defer_ms=300, prefix_defer_v2=True,
        request_timing=True, prefix_generated=False,
    ), ThreadPoolExecutor(4) as pool:
        state = metrics()
        assert state["slots"] == 4, sanitized_metrics(state)
        assert state["step_token_budget"] == 64, sanitized_metrics(state)
        assert state["prefix_defer_v2"] is True, sanitized_metrics(state)
        assert state["prefix_defer_ms"] == 300, sanitized_metrics(state)
        assert state["prefix_limit"] == 4096, sanitized_metrics(state)
        assert state["request_timing"] is True, sanitized_metrics(state)
        idle()
        start = metrics()

        bg_target = time.monotonic() + 0.10
        bg1 = pool.submit(
            request, ("bg-0", "en", background_prompt), 0, bg_target, 192,
            measure_chunks=True,
        )
        bg2 = pool.submit(
            request, ("bg-1", "en", background_prompt + "\nStart at 2 instead."),
            1, bg_target + 0.03, 192, measure_chunks=True,
        )
        wait_until(
            lambda s: (
                s["active"] == 2
                and s["decode_tokens"] >= start["decode_tokens"] + 6
                and s["tokens"] >= start["tokens"] + 2
            ),
            timeout=60,
        )
        lookups_before = metrics()["prefix_lookups"]

        a1 = pool.submit(
            request, ("A1", "en", parent_prompt), 2, time.monotonic() + 0.01,
            12, cache_key="step-defer-overlap",
        )
        wait_parent_decoding(lookups_before, timeout=60)
        a2 = pool.submit(
            request, ("A2", "en", followup_prompt), 3, time.monotonic() + 0.01,
            24, cache_key="step-defer-overlap",
        )

        results = {
            "bg1": bg1.result(),
            "bg2": bg2.result(),
            "A1": a1.result(),
            "A2": a2.result(),
        }
        for name, record in results.items():
            assert record.get("ok") is True, (
                name,
                record.get("status"),
                record.get("error"),
                record.get("tokens"),
                record.get("finish"),
                round(float(record.get("e2e_ms", 0.0)), 3),
            )

        final = idle()
        assert final["prefix_fallbacks"] == 0, sanitized_metrics(final)
        assert final["peak_step_tokens"] <= 64, sanitized_metrics(final)
        check_defer_conservation(final)
        assert final["prefix_defer_active"] == 0, sanitized_metrics(final)

        a2_event = results["A2"].get("prefix_defer_v1")
        assert isinstance(a2_event, dict), sanitized_metrics(final)
        assert float(a2_event.get("defer_ms", 0.0)) > 0, {
            "A2_prefix_defer_v1": a2_event,
        }
        if a2_event.get("reason") == "completed":
            assert a2_event.get("parent_hit") is True, a2_event
            assert results["A2"].get("reused_prompt_tokens", 0) > 0, {
                "A2_prefix_defer_v1": a2_event,
                "reused_prompt_tokens": results["A2"].get("reused_prompt_tokens"),
            }
        # Inputs and outputs are not logged; only the sanitized event/metrics.
        for name, record in results.items():
            assert "content" not in record, f"{name}: unexpected text field"
            assert "text" not in record, f"{name}: unexpected text field"

        gaps = [
            gap for gap in (
                max_sse_text_gap_ms(results["bg1"]),
                max_sse_text_gap_ms(results["bg2"]),
            )
            if gap is not None
        ]
        background_gap = max(gaps) if gaps else None
        reused = results["A2"].get("reused_prompt_tokens")
        print(
            "overlap defer check passed:",
            json.dumps({
                "A2_prefix_defer_v1": a2_event,
                "A2_reused_prompt_tokens": reused,
                "background_max_sse_text_gap_ms": (
                    None if background_gap is None
                    else round(background_gap, 3)
                ),
                "peak_step_tokens": final["peak_step_tokens"],
                "prefix_deferred": final["prefix_deferred"],
                "prefix_defer_completed": final["prefix_defer_completed"],
                "prefix_defer_timeout": final["prefix_defer_timeout"],
                "prefix_defer_revised": final["prefix_defer_revised"],
                "prefix_defer_cancelled": final["prefix_defer_cancelled"],
            }, ensure_ascii=False, sort_keys=True),
            flush=True,
        )


if __name__ == "__main__":
    check_startup_validation()
    check_overlap_defer()
    print("step_defer_http checks passed", flush=True)
