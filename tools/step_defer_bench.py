"""2x2 factorial benchmark for feature B (prefix_defer_v2 + step tokens).

The four arms are evaluated with feature A disabled
(TOKENFLOW_PREFIX_GENERATED=0), fixed 64-token prompt chunks, FCFS scheduling and
a fresh server per (trial, workload stratum, arm):

    B0: prefix_defer_ms=0   prefix_defer_v2=False step_tokens=0
    B1: prefix_defer_ms=D   prefix_defer_v2=True  step_tokens=0
    B2: prefix_defer_ms=0   prefix_defer_v2=False step_tokens=S
    B3: prefix_defer_ms=D   prefix_defer_v2=True  step_tokens=S

Two workload strata are covered:
  * mixed_overlap: long background decode streams plus same-key overlapping
    follow-up pairs with both long and short shared prefixes.
  * no_prefix_counterexample: low-load concurrent short prompts with distinct
    keys and no shared prefix.

Only metrics, lengths and sanitized event fields are exported. Prompt text and
model output text are never written to stdout, summary.json or report.md.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import socket
import time

from compare import instance, metrics, PORT
from serving import device


SCHEMA = "tokenflow-step-defer-2x2-b7-v1"
ARMS = ("B0", "B1", "B2", "B3")
STRATA = ("mixed_overlap", "no_prefix_counterexample")
STRATUM_DESCRIPTIONS = {
    "mixed_overlap": (
        "长背景解码流 + 同键重叠追问突发（长短混合前缀） / "
        "long background decode streams with same-key overlapping follow-ups "
        "using mixed long and short shared prefixes"
    ),
    "no_prefix_counterexample": (
        "无共享前缀的低负载短提示并发反例 / "
        "low-load concurrent short prompts with no shared prefix"
    ),
}
ARM_LABELS = {
    "B0": "B0 (defer off, step off)",
    "B1": "B1 (defer on, step off)",
    "B2": "B2 (defer off, step on)",
    "B3": "B3 (defer on, step on)",
}

STEP_TOKEN_CHUNK = 64
CFG_BUDGET = 8192
DEFAULT_TPOT_TARGET_MS = 35.0
ORDER_SEED = 20261231
HTTP_TIMEOUT_S = 130.0

MIXED_CYCLES = 2
BG_MAX_TOKENS = 512
PARENT_MAX_TOKENS = 12
LONG_FOLLOWUP_MAX_TOKENS = 24
SHORT_FOLLOWUP_MAX_TOKENS = 16
COUNTER_WAVES = 3
COUNTER_WIDTH = 2
COUNTER_MAX_TOKENS = 24

DEFER_KEYS = (
    "prefix_deferred",
    "prefix_defer_timeout",
    "prefix_defer_completed",
    "prefix_defer_hits",
    "prefix_defer_cancelled",
    "prefix_defer_over_cap",
    "prefix_defer_low_gain",
    "prefix_defer_revised",
)
ENGINE_KEYS = (
    "prefill_tokens",
    "decode_tokens",
    "completed",
    "cancelled",
    "rejected",
    "write_overflows",
    "prefix_lookups",
    "prefix_hits",
    "prefix_evictions",
    "prefix_fallbacks",
    "reused_prompt_tokens",
    "tokens",
    "steps",
    "queue_full",
    "queue_expired",
    "queue_predicted",
)
IDLE_KEYS = (
    "active",
    "queued",
    "outstanding",
    "positions",
    "reserved",
    "pending_frames",
    "pending_bytes",
    "prefix_defer_active",
)

MIXED_BACKGROUNDS = (
    (
        " b" * 180
        + "\nOutput a long comma-separated sequence of consecutive integers "
          "starting at 1. Continue until you are stopped. Output only numbers.",
        BG_MAX_TOKENS,
    ),
    (
        " b" * 180
        + "\nOutput a long comma-separated sequence of consecutive integers "
          "starting at 2. Continue until you are stopped. Output only numbers.",
        BG_MAX_TOKENS,
    ),
)
MIXED_LONG_PARENT = (
    " p" * 900
    + "\nCount the integers from 1 to 300 in order, separated by commas. "
      "Output only the list."
)
MIXED_LONG_FOLLOWUP = (
    MIXED_LONG_PARENT
    + "\nRepeat that same list once more, in the same order. "
      "Output only the list."
)
MIXED_SHORT_PARENT = (
    " s" * 220
    + "\nList the integers from 1 to 300 in order, separated by commas. "
      "Output only the numbers."
)
MIXED_SHORT_FOLLOWUP = (
    MIXED_SHORT_PARENT
    + "\nRepeat the last ten numbers from that list in order, separated by "
      "commas. Output only the numbers."
)


PRIMARY_METRICS = (
    "background_sse_gap_p95_ms",
    "background_sse_gap_p99_ms",
    "followup_ttft_p50_ms",
    "followup_ttft_p95_ms",
    "tpot_qualified_throughput_tps",
    "total_output_throughput_tps",
    "timeout_rate",
    "failure_rate",
    "reused_prompt_tokens_total",
    "parent_hit_rate",
    "wait_fallthrough_total",
    "peak_step_tokens",
)
METRIC_LABELS = {
    "background_sse_gap_p95_ms": "背景流非空 SSE 间隔 P95 (ms)",
    "background_sse_gap_p99_ms": "背景流非空 SSE 间隔 P99 (ms)",
    "followup_ttft_p50_ms": "追问客户端首字 ttft P50 (ms)",
    "followup_ttft_p95_ms": "追问客户端首字 ttft P95 (ms)",
    "tpot_qualified_throughput_tps": "TPOT 达标吞吐 (token/s)",
    "total_output_throughput_tps": "总输出吞吐 (token/s)",
    "timeout_rate": "超时率 timeout_rate",
    "failure_rate": "失败率 failure_rate",
    "reused_prompt_tokens_total": "实际复用 token 总量",
    "parent_hit_rate": "父命中率 parent_hit",
    "wait_fallthrough_total": "等待落空 timeout/cancelled/revised",
    "peak_step_tokens": "peak_step_tokens",
}
METRIC_DIGITS = {
    "background_sse_gap_p95_ms": 2,
    "background_sse_gap_p99_ms": 2,
    "followup_ttft_p50_ms": 2,
    "followup_ttft_p95_ms": 2,
    "tpot_qualified_throughput_tps": 4,
    "total_output_throughput_tps": 4,
    "timeout_rate": 6,
    "failure_rate": 6,
    "reused_prompt_tokens_total": 0,
    "parent_hit_rate": 4,
    "wait_fallthrough_total": 0,
    "peak_step_tokens": 0,
}
REGRESSION_DIRECTIONS = {
    "background_sse_gap_p95_ms": "lower_is_better",
    "background_sse_gap_p99_ms": "lower_is_better",
    "followup_ttft_p50_ms": "lower_is_better",
    "followup_ttft_p95_ms": "lower_is_better",
    "all_client_ttft_p50_ms": "lower_is_better",
    "all_client_ttft_p95_ms": "lower_is_better",
    "tpot_qualified_throughput_tps": "higher_is_better",
    "total_output_throughput_tps": "higher_is_better",
    "timeout_rate": "lower_is_better",
    "failure_rate": "lower_is_better",
    "wait_fallthrough_total": "lower_is_better",
    "reused_prompt_tokens_total": "higher_is_better",
    "parent_hit_rate": "higher_is_better",
    "insufficient_visible_tokens_requests": "lower_is_better",
}
EXTRA_METRICS = (
    "requests_total",
    "successful_requests",
    "failed_requests",
    "timeout_requests",
    "tpot_qualified_requests",
    "tpot_qualified_visible_tokens_total",
    "insufficient_visible_tokens_requests",
    "missing_tpot_requests",
    "unqualified_tpot_requests",
    "visible_output_tokens_total",
    "background_requests",
    "background_gap_samples",
    "background_sse_gap_p50_ms",
    "followup_requests",
    "followup_successful_requests",
    "all_client_ttft_p50_ms",
    "all_client_ttft_p95_ms",
    "reused_prompt_tokens_mean",
    "defer_event_requests",
    "parent_hit_count",
    "parent_hit_rate_over_keyed",
    "prefix_deferred_total",
    "prefix_defer_completed_total",
    "prefix_defer_timeout_total",
    "prefix_defer_cancelled_total",
    "prefix_defer_revised_total",
    "prefix_defer_over_cap_total",
    "prefix_defer_low_gain_total",
    "prefix_lookups",
    "prefix_hits",
    "prefix_evictions",
    "prefix_fallbacks",
    "wall_ms",
)
EXTRA_LABELS = {
    "requests_total": "请求总数",
    "successful_requests": "成功请求数",
    "failed_requests": "失败请求数",
    "timeout_requests": "超时请求数",
    "tpot_qualified_requests": "TPOT 达标请求数",
    "tpot_qualified_visible_tokens_total": "TPOT 达标可见 token 总量",
    "insufficient_visible_tokens_requests": "不足 2 个可见 token 请求数",
    "missing_tpot_requests": "缺少 tpot_ms 请求数",
    "unqualified_tpot_requests": "超过 TPOT 阈值请求数",
    "visible_output_tokens_total": "可见输出 token 总量",
    "background_requests": "背景流请求数",
    "background_gap_samples": "背景流 SSE 间隔样本数",
    "background_sse_gap_p50_ms": "背景流 SSE 间隔 P50 (ms)",
    "followup_requests": "追问请求数",
    "followup_successful_requests": "追问成功数",
    "all_client_ttft_p50_ms": "全部客户端首字 P50 (ms)",
    "all_client_ttft_p95_ms": "全部客户端首字 P95 (ms)",
    "reused_prompt_tokens_mean": "复用 token 均值/成功请求",
    "defer_event_requests": "defer 事件请求数",
    "parent_hit_count": "parent_hit 计数",
    "parent_hit_rate_over_keyed": "parent_hit / defer 事件",
    "prefix_deferred_total": "prefix_deferred",
    "prefix_defer_completed_total": "prefix_defer_completed",
    "prefix_defer_timeout_total": "prefix_defer_timeout",
    "prefix_defer_cancelled_total": "prefix_defer_cancelled",
    "prefix_defer_revised_total": "prefix_defer_revised",
    "prefix_defer_over_cap_total": "prefix_defer_over_cap",
    "prefix_defer_low_gain_total": "prefix_defer_low_gain",
    "prefix_lookups": "prefix_lookups",
    "prefix_hits": "prefix_hits",
    "prefix_evictions": "prefix_evictions",
    "prefix_fallbacks": "prefix_fallbacks",
    "wall_ms": "整段墙钟时间 (ms)",
}
EXTRA_DIGITS = {
    "all_client_ttft_p50_ms": 2,
    "all_client_ttft_p95_ms": 2,
    "background_sse_gap_p50_ms": 2,
    "reused_prompt_tokens_mean": 2,
    "parent_hit_rate_over_keyed": 4,
    "wall_ms": 1,
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def file_sha(path):
    try:
        with Path(path).open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    except OSError:
        return None


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _int(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        try:
            if math.isfinite(float(value)):
                return int(value)
        except (OverflowError, ValueError):
            pass
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def rnd(value, digits=6):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, digits)
    return value


def _safe_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    return str(value)


def quantile(values, percent):
    ordered = sorted(
        float(value)
        for value in values
        if finite_number(value)
    )
    if not ordered:
        return None
    index = max(1, math.ceil(len(ordered) * percent / 100.0)) - 1
    return ordered[index]


def trial_order(trial):
    """Deterministic random permutation rotated by trial number."""
    order = list(ARMS)
    random.Random(ORDER_SEED + int(trial)).shuffle(order)
    shift = (int(trial) - 1) % len(order)
    if shift:
        order = order[shift:] + order[:shift]
    return order


def arm_specs(args):
    return {
        "B0": {
            "prefix_tokens": args.prefix_tokens,
            "prefix_defer_ms": 0,
            "prefix_defer_v2": False,
            "step_tokens": 0,
        },
        "B1": {
            "prefix_tokens": args.prefix_tokens,
            "prefix_defer_ms": args.defer_ms,
            "prefix_defer_v2": True,
            "step_tokens": 0,
        },
        "B2": {
            "prefix_tokens": args.prefix_tokens,
            "prefix_defer_ms": 0,
            "prefix_defer_v2": False,
            "step_tokens": args.step_tokens,
        },
        "B3": {
            "prefix_tokens": args.prefix_tokens,
            "prefix_defer_ms": args.defer_ms,
            "prefix_defer_v2": True,
            "step_tokens": args.step_tokens,
        },
    }


def build_config(args, *, gpu=None, fingerprints=None):
    orders = {
        str(trial): trial_order(trial)
        for trial in range(1, int(args.trials) + 1)
    }
    return {
        "schema": SCHEMA,
        "out": str(args.out),
        "trials": int(args.trials),
        "slots": int(args.slots),
        "engine_slots": max(int(args.slots), 4),
        "step_tokens": int(args.step_tokens),
        "defer_ms": int(args.defer_ms),
        "tpot_target_ms": float(args.tpot_target_ms),
        "prefix_tokens": int(args.prefix_tokens),
        "chunk_tokens": STEP_TOKEN_CHUNK,
        "prefix_generated": False,
        "policy": "fcfs",
        "budget": CFG_BUDGET,
        "request_timing": True,
        "order_seed": ORDER_SEED,
        "orders": orders,
        "arms": arm_specs(args),
        "arm_labels": dict(ARM_LABELS),
        "strata": dict(STRATUM_DESCRIPTIONS),
        "workload": {
            "mixed_cycles": MIXED_CYCLES,
            "background_max_tokens": BG_MAX_TOKENS,
            "parent_max_tokens": PARENT_MAX_TOKENS,
            "long_followup_max_tokens": LONG_FOLLOWUP_MAX_TOKENS,
            "short_followup_max_tokens": SHORT_FOLLOWUP_MAX_TOKENS,
            "counter_waves": COUNTER_WAVES,
            "counter_width": COUNTER_WIDTH,
            "counter_max_tokens": COUNTER_MAX_TOKENS,
        },
        "gpu": gpu,
        "fingerprints": fingerprints or {},
    }


def _counter_prompt(index):
    letter = "abcdefghijklmnopqrstuvwxyz"[index % 26]
    return (
        (" " + letter) * 80
        + f"\nTask {index + 1}: list the integers from 1 to 40 in order, "
          "separated by commas. Output only the numbers."
    )


def sanitized_state(state):
    if not isinstance(state, dict):
        return state
    keys = (
        "policy",
        "slots",
        "engine_slots",
        "active",
        "queued",
        "outstanding",
        "positions",
        "reserved",
        "pending_frames",
        "pending_bytes",
        "prefix_defer_active",
        "prefix_deferred",
        "prefix_defer_completed",
        "prefix_defer_timeout",
        "prefix_defer_cancelled",
        "prefix_defer_revised",
        "prefix_defer_hits",
        "prefix_lookups",
        "prefix_hits",
        "decode_tokens",
        "prefill_tokens",
        "steps",
        "tokens",
        "peak_step_tokens",
        "step_token_budget",
        "prefix_defer_ms",
        "prefix_defer_v2",
        "prefix_limit",
        "prefix_generated",
        "prefix_fallbacks",
        "prefix_alignment",
        "chunk_tokens",
        "request_timing",
        "kv_budget",
    )
    return {key: state[key] for key in keys if key in state}


def wait_until(condition, timeout=60.0, label="condition"):
    deadline = time.monotonic() + timeout
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if condition(state):
            return state
        time.sleep(0.005)
    raise RuntimeError(f"{label}: {sanitized_state(state)}")


def wait_idle(timeout=60.0):
    state = wait_until(
        lambda snapshot: not any(_int(snapshot.get(key)) for key in IDLE_KEYS),
        timeout=timeout,
        label="server did not become idle",
    )
    require(
        _int(state.get("active")) == 0
        and _int(state.get("outstanding")) == 0
        and _int(state.get("reserved")) == 0
        and _int(state.get("prefix_defer_active")) == 0,
        f"idle assertions failed: {sanitized_state(state)}",
    )
    return state


def check_server_config(state, arm, spec, args):
    expected = {
        "policy": "fcfs",
        "kv_budget": CFG_BUDGET,
        "slots": int(args.slots),
        "engine_slots": max(int(args.slots), 4),
        "prefix_limit": int(args.prefix_tokens),
        "prefix_slots": int(args.slots),
        "prefix_alignment": STEP_TOKEN_CHUNK,
        "chunk_tokens": STEP_TOKEN_CHUNK,
        "step_token_budget": int(spec["step_tokens"]),
        "prefix_defer_ms": int(spec["prefix_defer_ms"]),
        "prefix_defer_v2": bool(spec["prefix_defer_v2"]),
        "prefix_generated": False,
        "request_timing": True,
    }
    actual = {key: state.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(
            f"{arm}: unexpected server configuration; "
            f"expected={expected} actual={actual}"
        )


def _stream_request(
    *,
    index,
    target,
    prompt,
    max_tokens,
    role,
    prefix_class,
    uid,
    cache_key=None,
    measure_chunks=False,
    timeout=HTTP_TIMEOUT_S,
):
    body = {
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
    }
    if cache_key is not None:
        body["prompt_cache_key"] = cache_key
    payload = json.dumps(body, ensure_ascii=False).encode()
    time.sleep(max(0.0, float(target) - time.monotonic()))
    sent = time.monotonic()
    record = {
        "uid": uid,
        "index": index,
        "role": role,
        "prefix_class": prefix_class,
        "ok": False,
        "timeout": False,
        "status": None,
        "error": None,
        "finish": None,
        "prompt": None,
        "tokens": 0,
        "ttft_ms": None,
        "tpot_ms": None,
        "wait_ms": None,
        "service_ms": None,
        "reused_prompt_tokens": 0,
        "prefix_defer_v1": None,
        "timing_v1": None,
    }
    if measure_chunks:
        record["chunks_ms"] = []
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    first = None
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            payload,
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        record["status"] = response.status
        if response.status != 200:
            detail = response.read(4096)
            try:
                parsed = json.loads(detail)
                record["error"] = str(parsed.get("error", "http error"))
                if isinstance(parsed, dict):
                    if "reason" in parsed:
                        record["status_reason"] = parsed["reason"]
                    if "wait_ms" in parsed:
                        record["wait_ms"] = parsed["wait_ms"]
            except ValueError:
                record["error"] = "http error"
        else:
            for line in response:
                if line.strip() == b"data: [DONE]":
                    record["ok"] = first is not None and "tokens" in record
                    break
                if not line.startswith(b"data: "):
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    error = chunk.get("error")
                    record["error"] = str(error)
                    if str(error).strip().lower() == "timeout":
                        record["timeout"] = True
                    break
                choice = chunk["choices"][0]
                content = choice.get("delta", {}).get("content") or ""
                if content:
                    now = time.monotonic()
                    if first is None:
                        first = now
                        record["ttft_ms"] = (first - sent) * 1000.0
                    if measure_chunks:
                        record["chunks_ms"].append(round((now - sent) * 1000.0, 6))
                if "tokenflow" in chunk:
                    stats = chunk["tokenflow"]
                    if isinstance(stats, dict):
                        record.update(stats)
                    record["finish"] = choice.get("finish_reason")
            else:
                record["error"] = "incomplete response"
    except (TimeoutError, socket.timeout):
        record["timeout"] = True
        record["error"] = "timeout"
    except (OSError, http.client.HTTPException, ValueError) as error:
        record["error"] = type(error).__name__
    finally:
        ended = time.monotonic()
        record["e2e_ms"] = (ended - sent) * 1000.0
        record["_sent_mono"] = sent
        record["_ended_mono"] = ended
        connection.close()
    return record


def finalize_request(record, t0):
    out = {}
    for key in (
        "uid",
        "index",
        "role",
        "prefix_class",
        "ok",
        "status",
        "status_reason",
        "error",
        "timeout",
        "finish",
        "prompt",
        "tokens",
        "ttft_ms",
        "tpot_ms",
        "e2e_ms",
        "wait_ms",
        "service_ms",
        "reused_prompt_tokens",
        "parent_still_active",
    ):
        if key in record:
            out[key] = _safe_value(record[key])
    event = record.get("prefix_defer_v1")
    if isinstance(event, dict):
        out["prefix_defer_v1"] = _safe_value(event)
    timing = record.get("timing_v1")
    if isinstance(timing, dict):
        out["timing_v1"] = _safe_value(timing)
    sent = record.get("_sent_mono")
    ended = record.get("_ended_mono")
    if finite_number(sent) and finite_number(ended):
        out["sent_ms"] = round((float(sent) - t0) * 1000.0, 3)
        out["ended_ms"] = round((float(ended) - t0) * 1000.0, 3)
    chunks = record.get("chunks_ms")
    if isinstance(chunks, list):
        gaps = []
        for left, right in zip(chunks, chunks[1:]):
            if finite_number(left) and finite_number(right):
                gap = float(right) - float(left)
                if gap >= 0:
                    gaps.append(round(gap, 3))
        out["chunk_count"] = len(chunks)
        out["chunk_gaps_ms"] = gaps
    return out


def segment_wall_ms(requests):
    sent = [
        float(record["sent_ms"])
        for record in requests
        if finite_number(record.get("sent_ms"))
    ]
    ended = [
        float(record["ended_ms"])
        for record in requests
        if finite_number(record.get("ended_ms"))
    ]
    if not sent or not ended:
        return 0.0
    return max(0.0, max(ended) - min(sent))


def wait_parent_decoding(lookups_before, timeout=60.0, expected_backgrounds=2):
    deadline = time.monotonic() + timeout
    baseline = None
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if baseline is None:
            if (
                _int(state.get("active")) == expected_backgrounds + 1
                and _int(state.get("prefix_lookups")) >= lookups_before + 1
            ):
                baseline = (
                    _int(state.get("steps")),
                    _int(state.get("decode_tokens")),
                )
        else:
            base_steps, base_decode = baseline
            steps = _int(state.get("steps")) - base_steps
            decoded = _int(state.get("decode_tokens")) - base_decode
            if steps >= 1 and decoded - expected_backgrounds * steps >= 2:
                return state
        time.sleep(0.005)
    raise RuntimeError(
        f"parent did not enter decode phase: {sanitized_state(state)}"
    )


def run_mixed_workload(args, trial, arm, before):
    t0 = time.monotonic() + 0.25
    parent_records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        bg_futures = []
        for bg_index, (prompt, limit) in enumerate(MIXED_BACKGROUNDS):
            future = pool.submit(
                _stream_request,
                index=bg_index,
                target=t0 + 0.02 * bg_index,
                prompt=prompt,
                max_tokens=limit,
                role="background",
                prefix_class="none",
                uid=f"mixed-{trial}-{arm}-bg{bg_index}",
                cache_key=None,
                measure_chunks=True,
            )
            bg_futures.append(future)
        wait_until(
            lambda snapshot: (
                _int(snapshot.get("active")) == 2
                and _int(snapshot.get("decode_tokens"))
                >= _int(before.get("decode_tokens")) + 6
                and _int(snapshot.get("tokens"))
                >= _int(before.get("tokens")) + 2
            ),
            timeout=90.0,
            label="background decode streams did not start",
        )
        pairs = (
            (
                "long",
                MIXED_LONG_PARENT,
                MIXED_LONG_FOLLOWUP,
                LONG_FOLLOWUP_MAX_TOKENS,
            ),
            (
                "short",
                MIXED_SHORT_PARENT,
                MIXED_SHORT_FOLLOWUP,
                SHORT_FOLLOWUP_MAX_TOKENS,
            ),
        )
        request_index = len(MIXED_BACKGROUNDS)
        for cycle in range(MIXED_CYCLES):
            for prefix_class, parent_prompt, child_prompt, child_limit in pairs:
                cache_key = (
                    f"step-defer-{trial}-{arm}-{cycle}-{prefix_class}"
                )
                lookups_before = _int(metrics().get("prefix_lookups"))
                parent_index = request_index
                request_index += 1
                parent_future = pool.submit(
                    _stream_request,
                    index=parent_index,
                    target=time.monotonic() + 0.01,
                    prompt=parent_prompt,
                    max_tokens=PARENT_MAX_TOKENS,
                    role="parent",
                    prefix_class=prefix_class,
                    uid=(
                        f"mixed-{trial}-{arm}-{cycle}-{prefix_class}-parent"
                    ),
                    cache_key=cache_key,
                    measure_chunks=False,
                )
                wait_parent_decoding(lookups_before, timeout=60.0)
                parent_active_at_child_send = not parent_future.done()
                child_index = request_index
                request_index += 1
                child_future = pool.submit(
                    _stream_request,
                    index=child_index,
                    target=time.monotonic() + 0.01,
                    prompt=child_prompt,
                    max_tokens=child_limit,
                    role="followup",
                    prefix_class=prefix_class,
                    uid=(
                        f"mixed-{trial}-{arm}-{cycle}-{prefix_class}-followup"
                    ),
                    cache_key=cache_key,
                    measure_chunks=False,
                )
                child_record = child_future.result()
                child_record["parent_still_active"] = (
                    parent_active_at_child_send
                )
                parent_record = parent_future.result()
                parent_records.append((parent_record, child_record))
                wait_until(
                    lambda snapshot: (
                        _int(snapshot.get("active")) <= 2
                        and _int(snapshot.get("queued")) == 0
                        and _int(snapshot.get("prefix_defer_active")) == 0
                    ),
                    timeout=60.0,
                    label=(
                        "mixed_overlap pair did not drain back to background "
                        "streams"
                    ),
                )
        bg_records = [future.result() for future in bg_futures]
    raw_records = bg_records + [
        record
        for pair in parent_records
        for record in pair
    ]
    raw_records.sort(key=lambda record: record.get("index", 0))
    finalized = [finalize_request(record, t0) for record in raw_records]
    return finalized, segment_wall_ms(finalized)


def run_counterexample_workload(args, trial, arm):
    t0 = time.monotonic() + 0.20
    records = []
    with ThreadPoolExecutor(max_workers=max(4, COUNTER_WIDTH)) as pool:
        for wave in range(COUNTER_WAVES):
            target = t0 if wave == 0 else time.monotonic() + 0.02
            futures = []
            for slot in range(COUNTER_WIDTH):
                index = wave * COUNTER_WIDTH + slot
                future = pool.submit(
                    _stream_request,
                    index=index,
                    target=target + 0.005 * slot,
                    prompt=_counter_prompt(index),
                    max_tokens=COUNTER_MAX_TOKENS,
                    role="concurrent_short",
                    prefix_class="none",
                    uid=f"counter-{trial}-{arm}-{wave}-{slot}",
                    cache_key=f"noprefix-{trial}-{arm}-{wave}-{slot}",
                    measure_chunks=False,
                )
                futures.append(future)
            for future in futures:
                records.append(future.result())
            wait_until(
                lambda snapshot: (
                    _int(snapshot.get("active")) == 0
                    and _int(snapshot.get("queued")) == 0
                    and _int(snapshot.get("outstanding")) == 0
                    and _int(snapshot.get("prefix_defer_active")) == 0
                ),
                timeout=60.0,
                label="counterexample wave did not drain",
            )
    records.sort(key=lambda record: record.get("index", 0))
    finalized = [finalize_request(record, t0) for record in records]
    return finalized, segment_wall_ms(finalized)


def execute_run(trial, stratum, arm, args, specs):
    spec = specs[arm]
    with instance(
        "fcfs",
        budget=CFG_BUDGET,
        slots=int(args.slots),
        engine_slots=max(int(args.slots), 4),
        step_tokens=int(spec["step_tokens"]),
        chunk_tokens=STEP_TOKEN_CHUNK,
        prefix_tokens=int(spec["prefix_tokens"]),
        prefix_slots=int(args.slots),
        prefix_align=True,
        request_timing=True,
        prefix_defer_ms=int(spec["prefix_defer_ms"]),
        prefix_defer_v2=bool(spec["prefix_defer_v2"]),
        prefix_generated=False,
    ):
        state = wait_idle()
        check_server_config(state, arm, spec, args)
        before = metrics()
        if stratum == "mixed_overlap":
            requests, wall_ms = run_mixed_workload(
                args, trial, arm, before
            )
        elif stratum == "no_prefix_counterexample":
            requests, wall_ms = run_counterexample_workload(
                args, trial, arm
            )
        else:
            raise RuntimeError(f"unknown stratum: {stratum}")
        after = wait_idle()
        defer_delta = {
            key: _int(after.get(key)) - _int(before.get(key))
            for key in DEFER_KEYS
        }
        engine_delta = {
            key: _int(after.get(key)) - _int(before.get(key))
            for key in ENGINE_KEYS
        }
        exit_sum = (
            defer_delta["prefix_defer_timeout"]
            + defer_delta["prefix_defer_completed"]
            + defer_delta["prefix_defer_cancelled"]
            + defer_delta["prefix_defer_revised"]
        )
        peak = _int(after.get("peak_step_tokens"))
        metric_block = compute_metrics(
            requests,
            wall_ms,
            defer_delta,
            engine_delta,
            peak,
            float(args.tpot_target_ms),
        )
        return {
            "trial": trial,
            "stratum": stratum,
            "arm": arm,
            "arm_config": dict(spec),
            "wall_ms": rnd(wall_ms, 3),
            "request_count": len(requests),
            "requests": requests,
            "defer_counters": defer_delta,
            "engine_counters": engine_delta,
            "peak_step_tokens": peak,
            "prefix_defer_active_end": _int(
                after.get("prefix_defer_active")
            ),
            "idle_prefix_tokens_end": _int(
                after.get("idle_prefix_tokens")
            ),
            "defer_conservation_ok": bool(
                _int(after.get("prefix_defer_active")) == 0
                and defer_delta["prefix_deferred"] == exit_sum
            ),
            "metrics": metric_block,
        }


def compute_metrics(
    requests,
    wall_ms,
    defer_counters=None,
    engine_counters=None,
    peak_step_tokens=0,
    tpot_target_ms=DEFAULT_TPOT_TARGET_MS,
):
    rows = list(requests or [])
    dc = dict(defer_counters or {})
    ec = dict(engine_counters or {})
    total = len(rows)
    successful = [
        row for row in rows if row.get("ok") is True
    ]
    failed = [
        row for row in rows if row.get("ok") is not True
    ]
    timeouts = [
        row
        for row in rows
        if bool(row.get("timeout"))
        or str(row.get("error", "")).strip().lower() == "timeout"
    ]
    visible_total = 0
    qualified_tokens = 0
    qualified_requests = 0
    insufficient = 0
    missing_tpot = 0
    unqualified_tpot = 0
    for row in successful:
        tokens_value = row.get("tokens")
        tokens = (
            _int(tokens_value)
            if finite_number(tokens_value)
            else 0
        )
        tokens = max(0, tokens)
        visible_total += tokens
        if tokens < 2:
            insufficient += 1
            continue
        tpot = row.get("tpot_ms")
        if not finite_number(tpot):
            missing_tpot += 1
            continue
        if float(tpot) <= float(tpot_target_ms):
            qualified_requests += 1
            qualified_tokens += tokens
        else:
            unqualified_tpot += 1
    wall_value = (
        float(wall_ms)
        if finite_number(wall_ms) and float(wall_ms) > 0
        else None
    )
    wall_seconds = wall_value / 1000.0 if wall_value is not None else None

    def rate(numerator, denominator):
        if not denominator:
            return None
        return rnd(float(numerator) / float(denominator), 6)

    gaps = []
    background = [
        row for row in rows if row.get("role") == "background"
    ]
    for row in background:
        raw_gaps = row.get("chunk_gaps_ms")
        if isinstance(raw_gaps, list):
            for gap in raw_gaps:
                if finite_number(gap) and float(gap) >= 0:
                    gaps.append(float(gap))

    def ttft_values(selection):
        values = []
        for row in selection:
            if row.get("ok") is not True:
                continue
            value = row.get("ttft_ms")
            if finite_number(value) and float(value) >= 0:
                values.append(float(value))
        return values

    followups = [
        row for row in rows if row.get("role") == "followup"
    ]
    followup_ttft = ttft_values(followups)
    all_ttft = ttft_values(rows)

    events = [
        row["prefix_defer_v1"]
        for row in rows
        if isinstance(row.get("prefix_defer_v1"), dict)
    ]
    parent_hits = sum(
        1 for event in events if event.get("parent_hit") is True
    )
    reasons = Counter(str(event.get("reason")) for event in events)
    defer_events = len(events)
    timeout_wait = _int(dc.get("prefix_defer_timeout"))
    cancelled_wait = _int(dc.get("prefix_defer_cancelled"))
    revised_wait = _int(dc.get("prefix_defer_revised"))
    if not any(
        key in dc
        for key in (
            "prefix_defer_timeout",
            "prefix_defer_cancelled",
            "prefix_defer_revised",
        )
    ):
        timeout_wait = reasons.get("timeout", 0)
        cancelled_wait = reasons.get("cancelled", 0)
        revised_wait = reasons.get("revised", 0)
    wait_fallthrough = timeout_wait + cancelled_wait + revised_wait
    deferred_total = _int(dc.get("prefix_deferred"))
    reused_total = sum(
        _int(row.get("reused_prompt_tokens"))
        for row in successful
    )
    reused_mean = (
        rnd(float(reused_total) / len(successful), 3)
        if successful
        else None
    )
    if followups:
        parent_hit_rate = rnd(float(parent_hits) / len(followups), 6)
    elif defer_events:
        parent_hit_rate = rnd(float(parent_hits) / defer_events, 6)
    else:
        parent_hit_rate = None
    parent_hit_rate_keyed = (
        rnd(float(parent_hits) / defer_events, 6)
        if defer_events
        else None
    )
    return {
        "requests_total": total,
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "timeout_requests": len(timeouts),
        "failure_rate": rate(len(failed), total),
        "timeout_rate": rate(len(timeouts), total),
        "wall_ms": rnd(wall_ms, 3) if finite_number(wall_ms) else None,
        "visible_output_tokens_total": visible_total,
        "total_output_throughput_tps": (
            rnd(float(visible_total) / wall_seconds, 4)
            if wall_seconds
            else None
        ),
        "tpot_target_ms": float(tpot_target_ms),
        "tpot_qualified_requests": qualified_requests,
        "tpot_qualified_visible_tokens_total": qualified_tokens,
        "tpot_qualified_throughput_tps": (
            rnd(float(qualified_tokens) / wall_seconds, 4)
            if wall_seconds
            else None
        ),
        "insufficient_visible_tokens_requests": insufficient,
        "missing_tpot_requests": missing_tpot,
        "unqualified_tpot_requests": unqualified_tpot,
        "background_requests": len(background),
        "background_gap_samples": len(gaps),
        "background_sse_gap_p50_ms": rnd(quantile(gaps, 50), 3),
        "background_sse_gap_p95_ms": rnd(quantile(gaps, 95), 3),
        "background_sse_gap_p99_ms": rnd(quantile(gaps, 99), 3),
        "followup_requests": len(followups),
        "followup_successful_requests": sum(
            1 for row in followups if row.get("ok") is True
        ),
        "followup_ttft_p50_ms": rnd(quantile(followup_ttft, 50), 3),
        "followup_ttft_p95_ms": rnd(quantile(followup_ttft, 95), 3),
        "all_client_ttft_p50_ms": rnd(quantile(all_ttft, 50), 3),
        "all_client_ttft_p95_ms": rnd(quantile(all_ttft, 95), 3),
        "reused_prompt_tokens_total": reused_total,
        "reused_prompt_tokens_mean": reused_mean,
        "defer_event_requests": defer_events,
        "parent_hit_count": parent_hits,
        "parent_hit_rate": parent_hit_rate,
        "parent_hit_rate_over_keyed": parent_hit_rate_keyed,
        "defer_reason_event_counts": {
            key: int(value) for key, value in sorted(reasons.items())
        },
        "defer_counters": {
            key: _int(dc.get(key)) for key in DEFER_KEYS
        },
        "prefix_deferred_total": deferred_total,
        "prefix_defer_completed_total": _int(
            dc.get("prefix_defer_completed")
        ),
        "prefix_defer_timeout_total": timeout_wait,
        "prefix_defer_cancelled_total": cancelled_wait,
        "prefix_defer_revised_total": revised_wait,
        "prefix_defer_hits_metric_total": _int(
            dc.get("prefix_defer_hits")
        ),
        "prefix_defer_over_cap_total": _int(
            dc.get("prefix_defer_over_cap")
        ),
        "prefix_defer_low_gain_total": _int(
            dc.get("prefix_defer_low_gain")
        ),
        "wait_fallthrough_total": wait_fallthrough,
        "wait_fallthrough_rate": (
            rnd(float(wait_fallthrough) / deferred_total, 6)
            if deferred_total > 0
            else (0.0 if wait_fallthrough == 0 else None)
        ),
        "peak_step_tokens": _int(peak_step_tokens),
        "prefill_tokens_total": _int(ec.get("prefill_tokens")),
        "decode_tokens_total": _int(ec.get("decode_tokens")),
        "prefix_lookups": _int(ec.get("prefix_lookups")),
        "prefix_hits": _int(ec.get("prefix_hits")),
        "prefix_evictions": _int(ec.get("prefix_evictions")),
        "prefix_fallbacks": _int(ec.get("prefix_fallbacks")),
    }


def aggregate_runs(runs, tpot_target_ms):
    combined_requests = []
    wall_total = 0.0
    defer_total = {key: 0 for key in DEFER_KEYS}
    engine_total = {}
    peak = 0
    for run in runs:
        combined_requests.extend(run.get("requests") or [])
        wall_total += float(run.get("wall_ms") or 0.0)
        run_defer = run.get("defer_counters") or {}
        for key in DEFER_KEYS:
            defer_total[key] += _int(run_defer.get(key))
        for key, value in run_defer.items():
            if key not in defer_total:
                defer_total[key] = _int(value)
        for key, value in (run.get("engine_counters") or {}).items():
            engine_total[key] = engine_total.get(key, 0) + _int(value)
        run_peak = run.get("peak_step_tokens")
        if run_peak is None:
            run_peak = (run.get("metrics") or {}).get("peak_step_tokens", 0)
        peak = max(peak, _int(run_peak))
    return compute_metrics(
        combined_requests,
        wall_total,
        defer_total,
        engine_total,
        peak,
        tpot_target_ms,
    )


def _difference(left, right):
    if not finite_number(left) or not finite_number(right):
        return None
    return rnd(float(left) - float(right), 6)


def pair_metrics(arm_metrics):
    result = {}
    for metric in PRIMARY_METRICS:
        values = {
            arm: (arm_metrics.get(arm) or {}).get(metric)
            for arm in ARMS
        }
        b3_b2 = _difference(values.get("B3"), values.get("B2"))
        b1_b0 = _difference(values.get("B1"), values.get("B0"))
        interaction = _difference(b3_b2, b1_b0)
        result[metric] = {
            "values": values,
            "B1_minus_B0": _difference(values.get("B1"), values.get("B0")),
            "B2_minus_B0": _difference(values.get("B2"), values.get("B0")),
            "B3_minus_B0": _difference(values.get("B3"), values.get("B0")),
            "B3_minus_B2": b3_b2,
            "B3_minus_B1": _difference(values.get("B3"), values.get("B1")),
            "B2_minus_B1": _difference(values.get("B2"), values.get("B1")),
            "interaction": interaction,
        }
    return result


def is_adverse(value, baseline, direction):
    if not finite_number(value) or not finite_number(baseline):
        return False
    delta = float(value) - float(baseline)
    tolerance = 1e-9
    if direction == "higher_is_better":
        return delta < -tolerance
    if direction == "lower_is_better":
        return delta > tolerance
    return False


def build_counterexamples(summary):
    entries = []
    for stratum in STRATA:
        data = (summary.get("strata") or {}).get(stratum)
        if not data:
            continue
        by_arm = data.get("by_arm") or {}
        for arm in ("B1", "B2", "B3"):
            for metric, direction in REGRESSION_DIRECTIONS.items():
                base_value = (by_arm.get("B0") or {}).get(metric)
                arm_value = (by_arm.get(arm) or {}).get(metric)
                if is_adverse(arm_value, base_value, direction):
                    entries.append({
                        "type": "metric_regression",
                        "stratum": stratum,
                        "scope": "aggregate",
                        "trial": None,
                        "contrast": f"{arm} - B0",
                        "arm": arm,
                        "baseline": "B0",
                        "metric": metric,
                        "baseline_value": base_value,
                        "comparison_value": arm_value,
                        "delta": _difference(arm_value, base_value),
                        "direction": direction,
                    })
        aggregate_paired = data.get("aggregate_paired") or {}
        for metric, direction in REGRESSION_DIRECTIONS.items():
            interaction = (
                aggregate_paired.get(metric) or {}
            ).get("interaction")
            if is_adverse(interaction, 0.0, direction):
                entries.append({
                    "type": "interaction_regression",
                    "stratum": stratum,
                    "scope": "aggregate",
                    "trial": None,
                    "contrast": "(B3 - B2) - (B1 - B0)",
                    "arm": None,
                    "baseline": "0",
                    "metric": metric,
                    "baseline_value": 0.0,
                    "comparison_value": interaction,
                    "delta": interaction,
                    "direction": direction,
                })
        by_trial = data.get("by_trial") or {}
        paired_by_trial = data.get("paired_by_trial") or {}
        trial_keys = sorted(
            by_trial,
            key=lambda key: int(key) if str(key).isdigit() else str(key),
        )
        for trial_key in trial_keys:
            trial_arms = by_trial.get(trial_key) or {}
            trial_number = (
                int(trial_key) if str(trial_key).isdigit() else trial_key
            )
            for arm in ("B1", "B2", "B3"):
                for metric, direction in REGRESSION_DIRECTIONS.items():
                    base_value = (trial_arms.get("B0") or {}).get(metric)
                    arm_value = (trial_arms.get(arm) or {}).get(metric)
                    if is_adverse(arm_value, base_value, direction):
                        entries.append({
                            "type": "metric_regression",
                            "stratum": stratum,
                            "scope": "trial",
                            "trial": trial_number,
                            "contrast": f"{arm} - B0",
                            "arm": arm,
                            "baseline": "B0",
                            "metric": metric,
                            "baseline_value": base_value,
                            "comparison_value": arm_value,
                            "delta": _difference(arm_value, base_value),
                            "direction": direction,
                        })
            trial_paired = paired_by_trial.get(trial_key) or {}
            for metric, direction in REGRESSION_DIRECTIONS.items():
                interaction = (
                    trial_paired.get(metric) or {}
                ).get("interaction")
                if is_adverse(interaction, 0.0, direction):
                    entries.append({
                        "type": "interaction_regression",
                        "stratum": stratum,
                        "scope": "trial",
                        "trial": trial_number,
                        "contrast": "(B3 - B2) - (B1 - B0)",
                        "arm": None,
                        "baseline": "0",
                        "metric": metric,
                        "baseline_value": 0.0,
                        "comparison_value": interaction,
                        "delta": interaction,
                        "direction": direction,
                    })
        for run in data.get("runs") or []:
            metric_block = run.get("metrics") or {}
            wait_total = _int(
                metric_block.get("wait_fallthrough_total")
            )
            if wait_total > 0:
                entries.append({
                    "type": "wait_fallthrough",
                    "stratum": stratum,
                    "scope": "run",
                    "trial": run.get("trial"),
                    "arm": run.get("arm"),
                    "wait_fallthrough_total": wait_total,
                    "timeout": _int(
                        metric_block.get("prefix_defer_timeout_total")
                    ),
                    "cancelled": _int(
                        metric_block.get("prefix_defer_cancelled_total")
                    ),
                    "revised": _int(
                        metric_block.get("prefix_defer_revised_total")
                    ),
                    "completed": _int(
                        metric_block.get("prefix_defer_completed_total")
                    ),
                })
            failed = _int(metric_block.get("failed_requests"))
            if failed > 0:
                errors = Counter(
                    str(row.get("error") or "unknown")
                    for row in (run.get("requests") or [])
                    if row.get("ok") is not True
                )
                entries.append({
                    "type": "request_failure",
                    "stratum": stratum,
                    "scope": "run",
                    "trial": run.get("trial"),
                    "arm": run.get("arm"),
                    "failed_requests": failed,
                    "timeout_requests": _int(
                        metric_block.get("timeout_requests")
                    ),
                    "errors": {
                        key: int(value)
                        for key, value in sorted(errors.items())
                    },
                })
    return {
        "designed_stratum": "no_prefix_counterexample",
        "entries": entries,
    }


def summarize_experiment(config, runs):
    tpot_target = float(
        config.get("tpot_target_ms", DEFAULT_TPOT_TARGET_MS)
    )
    strata_out = {}
    for stratum in STRATA:
        stratum_runs = sorted(
            [
                run for run in runs
                if run.get("stratum") == stratum
            ],
            key=lambda run: (
                _int(run.get("trial")),
                ARMS.index(run["arm"]) if run.get("arm") in ARMS else 99,
            ),
        )
        by_arm = {}
        for arm in ARMS:
            arm_runs = [
                run for run in stratum_runs
                if run.get("arm") == arm
            ]
            if arm_runs:
                by_arm[arm] = aggregate_runs(arm_runs, tpot_target)
            else:
                by_arm[arm] = compute_metrics(
                    [], 0.0, {}, {}, 0, tpot_target
                )
        trial_values = sorted({
            _int(run.get("trial"))
            for run in stratum_runs
            if "trial" in run
        })
        by_trial = {}
        for trial in trial_values:
            trial_key = str(trial)
            by_trial[trial_key] = {}
            for arm in ARMS:
                run = next(
                    (
                        candidate
                        for candidate in stratum_runs
                        if _int(candidate.get("trial")) == trial
                        and candidate.get("arm") == arm
                    ),
                    None,
                )
                if run is None:
                    by_trial[trial_key][arm] = compute_metrics(
                        [], 0.0, {}, {}, 0, tpot_target
                    )
                else:
                    by_trial[trial_key][arm] = (
                        run.get("metrics")
                        or compute_metrics(
                            run.get("requests") or [],
                            run.get("wall_ms") or 0.0,
                            run.get("defer_counters") or {},
                            run.get("engine_counters") or {},
                            run.get("peak_step_tokens") or 0,
                            tpot_target,
                        )
                    )
        paired_by_trial = {
            trial_key: pair_metrics(arms)
            for trial_key, arms in by_trial.items()
        }
        aggregate_paired = pair_metrics(by_arm)
        strata_out[stratum] = {
            "description": STRATUM_DESCRIPTIONS.get(stratum, stratum),
            "runs": stratum_runs,
            "by_arm": by_arm,
            "by_trial": by_trial,
            "paired_by_trial": paired_by_trial,
            "aggregate_paired": aggregate_paired,
            "aggregate_interaction": {
                metric: aggregate_paired[metric]["interaction"]
                for metric in PRIMARY_METRICS
            },
        }
    summary = {
        "schema": config.get("schema", SCHEMA),
        "generated_at": time.strftime(
            "%Y-%m-%d %H:%M:%S UTC", time.gmtime()
        ),
        "config": config,
        "strata": strata_out,
    }
    summary["counterexamples"] = build_counterexamples(summary)
    return summary


def fmt(value, digits=2):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        if digits == 0:
            return f"{value:.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def fmt_delta(value, digits=2):
    if value is None:
        return "n/a"
    if not finite_number(value):
        return "n/a"
    if abs(float(value)) <= 1e-9:
        return f"{0:.{digits}f}" if digits else "0"
    sign = "+" if float(value) > 0 else ""
    if digits == 0:
        return f"{sign}{float(value):.0f}"
    return f"{sign}{float(value):.{digits}f}"


def delta_direction(value):
    if not finite_number(value):
        return "无数据"
    if abs(float(value)) <= 1e-9:
        return "持平"
    return "数值上升" if float(value) > 0 else "数值下降"


def _render_primary_table(metric_source, paired, lines):
    lines.append(
        "|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|"
        "交互 (B3-B2)-(B1-B0)|"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for metric in PRIMARY_METRICS:
        digits = METRIC_DIGITS.get(metric, 2)
        values = {
            arm: (metric_source.get(arm) or {}).get(metric)
            for arm in ARMS
        }
        pair = paired.get(metric) or {}
        lines.append(
            f"|{METRIC_LABELS.get(metric, metric)}|"
            + "|".join(
                fmt(values[arm], digits) for arm in ARMS
            )
            + f"|{fmt_delta(pair.get('B3_minus_B0'), digits)}"
            + f"|{fmt_delta(pair.get('B3_minus_B2'), digits)}"
            + f"|{fmt_delta(pair.get('B1_minus_B0'), digits)}"
            + f"|{fmt_delta(pair.get('interaction'), digits)}|"
        )


def _render_extra_table(by_arm, lines):
    lines.append("|指标 Metric|B0|B1|B2|B3|")
    lines.append("|---|---:|---:|---:|---:|")
    for metric in EXTRA_METRICS:
        digits = EXTRA_DIGITS.get(metric, 0)
        lines.append(
            f"|{EXTRA_LABELS.get(metric, metric)}|"
            + "|".join(
                fmt((by_arm.get(arm) or {}).get(metric), digits)
                for arm in ARMS
            )
            + "|"
        )


def _render_defer_table(by_arm, lines):
    lines.append(
        "|组 Arm|defer 事件|parent_hit|parent_hit_rate|deferred|completed|"
        "timeout|cancelled|revised|over_cap|low_gain|等待落空合计|"
        "peak_step_tokens|"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for arm in ARMS:
        block = by_arm.get(arm) or {}
        lines.append(
            f"|{arm}|{fmt(block.get('defer_event_requests'), 0)}|"
            f"{fmt(block.get('parent_hit_count'), 0)}|"
            f"{fmt(block.get('parent_hit_rate'), 4)}|"
            f"{fmt(block.get('prefix_deferred_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_completed_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_timeout_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_cancelled_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_revised_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_over_cap_total'), 0)}|"
            f"{fmt(block.get('prefix_defer_low_gain_total'), 0)}|"
            f"{fmt(block.get('wait_fallthrough_total'), 0)}|"
            f"{fmt(block.get('peak_step_tokens'), 0)}|"
        )


def _render_event_reason_table(by_arm, lines):
    reason_keys = sorted({
        key
        for arm in ARMS
        for key in (
            ((by_arm.get(arm) or {}).get("defer_reason_event_counts") or {})
        )
    })
    if not reason_keys:
        lines.append("- 未观察到 `prefix_defer_v1` 事件。")
        return
    lines.append("|组 Arm|" + "|".join(reason_keys) + "|")
    lines.append("|---|" + "|".join("---:" for _ in reason_keys) + "|")
    for arm in ARMS:
        counts = (
            (by_arm.get(arm) or {}).get("defer_reason_event_counts") or {}
        )
        lines.append(
            f"|{arm}|"
            + "|".join(str(_int(counts.get(key))) for key in reason_keys)
            + "|"
        )


def _render_stratum(stratum, data, lines):
    lines.append(f"## 负载分层：`{stratum}`")
    lines.append("")
    lines.append(data.get("description", stratum))
    lines.append("")
    by_arm = data.get("by_arm") or {}
    lines.append("### 汇总（全部轮次合并）")
    lines.append("")
    lines.append("|组 Arm|配置|")
    lines.append("|---|---|")
    arms_config = data.get("arms_config") or {}
    for arm in ARMS:
        lines.append(f"|{ARM_LABELS.get(arm, arm)}|{arms_config.get(arm, '')}|")
    lines.append("")
    lines.append("#### 主指标与联动交互效应（汇总）")
    lines.append("")
    _render_primary_table(
        by_arm, data.get("aggregate_paired") or {}, lines
    )
    lines.append("")
    lines.append("#### 其他指标（汇总）")
    lines.append("")
    _render_extra_table(by_arm, lines)
    lines.append("")
    lines.append("#### 等待、父命中与峰值步长（汇总）")
    lines.append("")
    _render_defer_table(by_arm, lines)
    lines.append("")
    lines.append("#### 等待原因事件计数（SSE `prefix_defer_v1.reason`，汇总）")
    lines.append("")
    _render_event_reason_table(by_arm, lines)
    lines.append("")
    lines.append("#### 数据驱动观察（由汇总数值生成，不预设方向）")
    lines.append("")
    aggregate_paired = data.get("aggregate_paired") or {}
    for metric in PRIMARY_METRICS:
        pair = aggregate_paired.get(metric) or {}
        values = pair.get("values") or {}
        digits = METRIC_DIGITS.get(metric, 2)
        lines.append(
            f"- {METRIC_LABELS.get(metric, metric)}: "
            f"B0={fmt(values.get('B0'), digits)}, "
            f"B1={fmt(values.get('B1'), digits)}, "
            f"B2={fmt(values.get('B2'), digits)}, "
            f"B3={fmt(values.get('B3'), digits)}; "
            f"B3-B2={fmt_delta(pair.get('B3_minus_B2'), digits)}"
            f"（{delta_direction(pair.get('B3_minus_B2'))}）, "
            f"B1-B0={fmt_delta(pair.get('B1_minus_B0'), digits)}"
            f"（{delta_direction(pair.get('B1_minus_B0'))}）, "
            f"交互=(B3-B2)-(B1-B0)="
            f"{fmt_delta(pair.get('interaction'), digits)}"
            f"（{delta_direction(pair.get('interaction'))}）; "
            f"B3-B0={fmt_delta(pair.get('B3_minus_B0'), digits)}"
            f"（{delta_direction(pair.get('B3_minus_B0'))}）."
        )
    lines.append("")
    by_trial = data.get("by_trial") or {}
    paired_by_trial = data.get("paired_by_trial") or {}
    if by_trial:
        lines.append("### 逐轮配对差值与交互效应")
        lines.append("")
        trial_keys = sorted(
            by_trial,
            key=lambda key: int(key) if str(key).isdigit() else str(key),
        )
        for trial_key in trial_keys:
            lines.append(f"#### 第 {trial_key} 轮 / Trial {trial_key}")
            lines.append("")
            _render_primary_table(
                by_trial.get(trial_key) or {},
                paired_by_trial.get(trial_key) or {},
                lines,
            )
            lines.append("")


def _render_counterexamples(summary, lines):
    counter = summary.get("counterexamples") or {}
    entries = counter.get("entries") or []
    lines.append("## 反例清单（全部保留）")
    lines.append("")
    lines.append(
        f"- 设计内反例负载：`{counter.get('designed_stratum')}`；"
        "逐轮逐组结果与原始逐请求数值均保留在 `summary.json`，"
        "上方同名章节已完整列出该负载。"
    )
    regressions = [
        entry for entry in entries
        if entry.get("type") in ("metric_regression", "interaction_regression")
    ]
    waits = [
        entry for entry in entries
        if entry.get("type") == "wait_fallthrough"
    ]
    failures = [
        entry for entry in entries
        if entry.get("type") == "request_failure"
    ]
    lines.append("")
    lines.append("### 指标负向变化（按指标方向与容差由数据判定）")
    lines.append("")
    if regressions:
        lines.append(
            "|类型|分层|范围|轮次|对比|指标|基线值|处理值|差值|指标方向|"
        )
        lines.append(
            "|---|---|---|---:|---|---|---:|---:|---:|---|"
        )
        for entry in regressions:
            metric = entry.get("metric")
            digits = METRIC_DIGITS.get(metric, EXTRA_DIGITS.get(metric, 4))
            trial = entry.get("trial")
            trial_cell = "n/a" if trial is None else str(trial)
            lines.append(
                f"|{entry.get('type')}|{entry.get('stratum')}|"
                f"{entry.get('scope')}|{trial_cell}|"
                f"{entry.get('contrast')}|"
                f"{METRIC_LABELS.get(metric, EXTRA_LABELS.get(metric, metric))}|"
                f"{fmt(entry.get('baseline_value'), digits)}|"
                f"{fmt(entry.get('comparison_value'), digits)}|"
                f"{fmt_delta(entry.get('delta'), digits)}|"
                f"{entry.get('direction')}|"
            )
    else:
        lines.append(
            "- 在预设指标方向与容差内，本次数据未检测到指标负向变化。"
        )
    lines.append("")
    lines.append("### 等待落空（timeout / cancelled / revised）")
    lines.append("")
    if waits:
        lines.append(
            "|分层|轮次|组|timeout|cancelled|revised|completed|合计|"
        )
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for entry in waits:
            lines.append(
                f"|{entry.get('stratum')}|{entry.get('trial')}|"
                f"{entry.get('arm')}|{entry.get('timeout')}|"
                f"{entry.get('cancelled')}|{entry.get('revised')}|"
                f"{entry.get('completed')}|"
                f"{entry.get('wait_fallthrough_total')}|"
            )
    else:
        lines.append(
            "- 本次数据未记录到 timeout/cancelled/revised 等待落空。"
        )
    lines.append("")
    lines.append("### 超时与失败请求")
    lines.append("")
    if failures:
        lines.append(
            "|分层|轮次|组|失败数|超时数|错误类型计数|"
        )
        lines.append("|---|---:|---|---:|---:|---|")
        for entry in failures:
            errors = entry.get("errors") or {}
            error_text = ", ".join(
                f"{key}:{value}" for key, value in sorted(errors.items())
            )
            lines.append(
                f"|{entry.get('stratum')}|{entry.get('trial')}|"
                f"{entry.get('arm')}|{entry.get('failed_requests')}|"
                f"{entry.get('timeout_requests')}|{error_text}|"
            )
    else:
        lines.append("- 本次数据未记录到超时或失败请求。")
    lines.append("")


def render_report(summary):
    config = summary.get("config") or {}
    lines = [
        "# 特性 B 2×2 双因素基准报告 / Step-Defer 2x2 Benchmark Report",
        "",
        f"生成时间 / Generated: {summary.get('generated_at')}",
        "",
        "本报告与 `summary.json` 不包含任何提示词原文或模型输出原文；"
        "只保留长度、耗时、吞吐、复用/等待计数、SSE 事件字段和错误类型。",
        "",
        "## 运行配置",
        "",
        "|项 Item|值 Value|",
        "|---|---|",
        f"|输出目录 out|`{config.get('out')}`|",
        f"|轮数 trials|{config.get('trials')}|",
        f"|slots|{config.get('slots')}|",
        f"|step_tokens|{config.get('step_tokens')}|",
        f"|defer_ms|{config.get('defer_ms')}|",
        f"|TPOT 达标阈值 T (ms)|{fmt(config.get('tpot_target_ms'), 3)}|",
        f"|prefix_tokens|{config.get('prefix_tokens')}|",
        f"|chunk_tokens|{config.get('chunk_tokens')}|",
        f"|prefix_generated|{config.get('prefix_generated')}|",
        f"|policy / budget|{config.get('policy')} / {config.get('budget')}|",
        f"|GPU|{config.get('gpu') if config.get('gpu') else 'n/a'}|",
        "",
        "### 四组 2×2 配置",
        "",
        "|组 Arm|prefix_defer_ms|prefix_defer_v2|step_tokens|说明|",
        "|---|---:|---|---:|---|",
    ]
    arm_configs = config.get("arms") or {}
    for arm in ARMS:
        spec = arm_configs.get(arm) or {}
        lines.append(
            f"|{arm}|{spec.get('prefix_defer_ms', 'n/a')}|"
            f"{spec.get('prefix_defer_v2', 'n/a')}|"
            f"{spec.get('step_tokens', 'n/a')}|"
            f"{ARM_LABELS.get(arm, arm)}|"
        )
    lines.extend([
        "",
        "每个 (轮次, 负载分层, 组) 使用独立服务实例，固定 `TOKENFLOW_PREFIX_GENERATED=0`、"
        "FCFS、8192 KV 预算与 64-token 分块，避免跨组缓存/计数器残留。",
        "",
        "### 确定性轮换顺序",
        "",
        "|轮次 Trial|组顺序 Order|",
        "|---|---|",
    ])
    orders = config.get("orders") or {}
    for trial_key in sorted(
        orders,
        key=lambda key: int(key) if str(key).isdigit() else str(key),
    ):
        lines.append(f"|{trial_key}|{' → '.join(orders[trial_key])}|")
    lines.extend([
        "",
        "### 指标口径",
        "",
        "- 背景流 SSE 间隔：`measure_chunks=True` 记录的非空文本增量时间戳相邻差值，"
        "取 P95/P99。",
        "- 追问首字：追问客户端 `ttft_ms` 的 P50/P95。",
        "- TPOT 达标吞吐：成功请求中 `tpot_ms <= T` 且可见输出 token 数 >=2 的"
        "可见输出 token 总量 / 整段墙钟时间；不足 2 个可见 token 的请求单独统计，"
        "不默认计入达标。",
        "- 总输出吞吐：全部成功请求可见输出 token 总量 / 同一整段墙钟时间。",
        "- `parent_hit`：统计 SSE 末帧 `prefix_defer_v1.parent_hit`；"
        "有追问请求时以追问请求数为分母，否则以实际收到的 defer 事件请求数为分母。",
        "- 等待落空：服务端 `prefix_defer_timeout + prefix_defer_cancelled + "
        "prefix_defer_revised` 的本段增量。",
        "- 联动交互效应：`(B3 - B2) - (B1 - B0)`；逐轮与汇总均给出。",
        "",
    ])
    strata = summary.get("strata") or {}
    for stratum in STRATA:
        data = strata.get(stratum)
        if not data:
            continue
        data = dict(data)
        data["arms_config"] = {
            arm: (
                f"defer_ms={spec.get('prefix_defer_ms')}, "
                f"v2={spec.get('prefix_defer_v2')}, "
                f"step={spec.get('step_tokens')}"
            )
            for arm, spec in arm_configs.items()
        }
        _render_stratum(stratum, data, lines)
    _render_counterexamples(summary, lines)
    lines.extend([
        "## 复算与说明",
        "",
        f"复算命令：",
        "",
        "~~~bash",
        f"python3 tools/step_defer_bench.py --out {config.get('out')} "
        f"--trials {config.get('trials')} --slots {config.get('slots')} "
        f"--step-tokens {config.get('step_tokens')} "
        f"--defer-ms {config.get('defer_ms')} "
        f"--tpot-target-ms {config.get('tpot_target_ms')} "
        f"--prefix-tokens {config.get('prefix_tokens')}",
        "~~~",
        "",
        "- 离线合成数据冒烟与 `py_compile` 不启动 GPU 服务；真实运行按 "
        "`docs/usage.md` 准备模型与 `build/tokenflow`。",
        "- 详细逐请求数值、SSE 间隔数组、事件字段与全部反例条目见 "
        "`summary.json`；其中不含提示词或模型回复原文。",
        "",
    ])
    return "\n".join(lines)


def write_outputs(out, summary):
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ) + "\n",
        encoding="utf8",
        newline="\n",
    )
    (output / "report.md").write_text(
        render_report(summary),
        encoding="utf8",
        newline="\n",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("build/step-defer-2x2"),
        help="output directory (default: build/step-defer-2x2)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="number of trials; deterministic shuffled arm order per trial "
             "(default: 3, 5 is supported)",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=4,
        help="execution slots (default: 4; mixed_overlap requires 4..8)",
    )
    parser.add_argument(
        "--step-tokens",
        type=int,
        default=64,
        help="shared step token budget for B2/B3 (default: 64)",
    )
    parser.add_argument(
        "--defer-ms",
        type=int,
        default=300,
        help="prefix defer cap D in ms for B1/B3 (default: 300)",
    )
    parser.add_argument(
        "--tpot-target-ms",
        type=float,
        default=DEFAULT_TPOT_TARGET_MS,
        help="fixed TPOT qualification threshold T in ms (default: 35.0)",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=4096,
        help="idle prefix position budget (default: 4096)",
    )
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if not 4 <= args.slots <= 8:
        parser.error("--slots must be in 4..8 for the mixed_overlap workload")
    if not 1 <= args.defer_ms <= 1000:
        parser.error("--defer-ms must be in 1..1000")
    if not math.isfinite(args.tpot_target_ms) or args.tpot_target_ms <= 0:
        parser.error("--tpot-target-ms must be a positive finite number")
    if not 64 <= args.prefix_tokens <= 8192:
        parser.error("--prefix-tokens must be in 64..8192")
    max_batch = max(256, max(args.slots, 4) * STEP_TOKEN_CHUNK)
    if not args.slots <= args.step_tokens <= max_batch:
        parser.error(
            f"--step-tokens must be in {args.slots}..{max_batch} for slots="
            f"{args.slots}"
        )
    return args


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = arm_specs(args)
    gpu = device()
    fingerprints = {
        "tokenflow": file_sha("build/tokenflow"),
        "qwen.gguf": file_sha(".local/qwen.gguf"),
    }
    config = build_config(args, gpu=gpu, fingerprints=fingerprints)
    runs = []
    for trial in range(1, int(args.trials) + 1):
        order = trial_order(trial)
        for stratum in STRATA:
            for arm in order:
                print(
                    f"[step-defer] stratum={stratum} trial={trial} arm={arm}",
                    flush=True,
                )
                row = execute_run(trial, stratum, arm, args, specs)
                runs.append(row)
                metric_block = row["metrics"]
                print(
                    f"[step-defer] done stratum={stratum} trial={trial} "
                    f"arm={arm} wall_ms={fmt(metric_block.get('wall_ms'), 1)} "
                    f"tpot_qualified_tps="
                    f"{fmt(metric_block.get('tpot_qualified_throughput_tps'), 3)} "
                    f"bg_p95_ms="
                    f"{fmt(metric_block.get('background_sse_gap_p95_ms'), 1)} "
                    f"followup_p95_ms="
                    f"{fmt(metric_block.get('followup_ttft_p95_ms'), 1)} "
                    f"fail={metric_block.get('failed_requests')}/"
                    f"{metric_block.get('requests_total')}",
                    flush=True,
                )
    summary = summarize_experiment(config, runs)
    write_outputs(out, summary)
    print(
        f"wrote {out / 'summary.json'} and {out / 'report.md'}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run(parse_args())
