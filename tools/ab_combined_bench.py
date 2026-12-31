"""A+B+E combined-stack benchmark (generated KV + shared-budget defer + selected eviction).

Four arms, all with FCFS, slots=4, prefix_slots=6, chunk_tokens=64 and a
8192-token KV budget:

    C1_base      : prefix_tokens=2048, prefix_generated=False, defer=0, step=0, evict=lru
    A_only       : prefix_tokens=2048, prefix_generated=True,  defer=0, step=0, evict=lru
    AB_lru       : prefix_tokens=2048, prefix_generated=True,  defer=300, v2=True, step=64, evict=lru
    ABE_density  : prefix_tokens=2048, prefix_generated=True,  defer=300, v2=True, step=64,
                   evict=<--evict-policy>, default decay (E3)

The fourth arm keeps the key name `ABE_density` so tools/plot_ab_combined.py
continues to work unchanged; its actual prefix_evict policy is selected by
`--evict-policy` (choices: freq / density / decay; default: decay).

Workload: one combined replay that exercises all three mechanisms at once:
  * fixed histories for 3 hot multi-turn sessions (3 turns each), generated
    once on a cache-off server and then replayed turn by turn;
  * 2 background long decode streams kept active during the replay;
  * same-key overlapping follow-up pairs inserted in the gaps between
    multi-turn cycles (Feature B V2 defer);
  * one-shot long-answer interference requests inserted in the gaps under a
    tight 2048-token prefix budget (Phase 3 eviction protection for the
    selected policy).

Only statistics, token lengths, counters, timings and SHA256 digests are
exported. Prompt text and model reply text never enter stdout, summary.json or
report.md. A `--self-test` switch runs the full summary/report path on
synthetic data without starting a GPU server.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import socket
import threading
import time

from compare import instance, metrics, PORT
from serving import device


SCHEMA = "tokenflow-ab-combined-v1"
POLICY = "fcfs"
CFG_BUDGET = 8192
SLOTS = 4
PREFIX_SLOTS = 6
ENGINE_SLOTS = max(SLOTS, PREFIX_SLOTS, 4)
CHUNK_TOKENS = 64
STEP_TOKENS = 64
DEFER_MS = 300
PREFIX_ALIGN = True
ORDER_SEED = 20261231
HTTP_TIMEOUT_S = 130.0

HOT_SESSIONS = 3
SESSION_TURNS = 3
HOT_CYCLES = 3
SESSION_TURN_MAX_TOKENS = 24
HOT_FILLER_REPEATS = (260, 300, 340)
BG_COUNT = 2
BG_MAX_TOKENS = 512
PARENT_MAX_TOKENS = 12
LONG_FOLLOWUP_MAX_TOKENS = 24
SHORT_FOLLOWUP_MAX_TOKENS = 16
ONESHOT_PER_GAP = 2
ONESHOT_FILLER_REPEATS = 720

ARM_LABELS = {
    "C1_base": "C1_base (input prefix cache)",
    "A_only": "A_only (+generated-answer KV)",
    "AB_lru": "AB_lru (A + defer_v2 + step=64, LRU)",
    "ABE_density": "ABE_density (A + B + density eviction)",
}
ARM_DESCRIPTIONS = {
    "C1_base": (
        "Baseline input-prefix cache: prefix_generated=False, defer=0, "
        "step_tokens=0, prefix_evict=lru"
    ),
    "A_only": (
        "Feature A only: prefix_generated=True keeps generated answer KV, "
        "defer=0, step_tokens=0, prefix_evict=lru"
    ),
    "AB_lru": (
        "Feature A+B: generated answer KV + prefix_defer_v2(300 ms) + "
        "step_tokens=64, LRU eviction"
    ),
    "ABE_density": (
        "Full A+B+E2 stack: generated answer KV + prefix_defer_v2(300 ms) + "
        "step_tokens=64 + density eviction"
    ),
}
ARMS = ("C1_base", "A_only", "AB_lru", "ABE_density")
FOURTH_ARM_KEY = "ABE_density"
EVICT_POLICY_CHOICES = ("freq", "density", "decay")
EVICT_POLICY_TAGS = {
    "lru": "E0",
    "freq": "E1",
    "density": "E2",
    "decay": "E3",
}
EVICT_POLICY_LABELS = {
    "lru": "E0 (LRU)",
    "freq": "E1 (Freq)",
    "density": "E2 (Density)",
    "decay": "E3 (Decay)",
}


def selected_evict_policy(args):
    return str(getattr(args, "evict_policy", "decay"))


def make_arm_labels(evict_policy):
    labels = dict(ARM_LABELS)
    labels[FOURTH_ARM_KEY] = (
        f"{FOURTH_ARM_KEY} (A + B + {evict_policy} eviction)"
    )
    return labels


def make_arm_descriptions(evict_policy):
    descriptions = dict(ARM_DESCRIPTIONS)
    tag = EVICT_POLICY_TAGS.get(evict_policy, evict_policy.upper())
    descriptions[FOURTH_ARM_KEY] = (
        f"Full A+B+{tag} stack: generated answer KV + "
        f"prefix_defer_v2(300 ms) + step_tokens=64 + "
        f"{evict_policy} eviction"
    )
    return descriptions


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

REGRESSION_DIRECTIONS = {
    "reused_prompt_tokens_total": "higher_is_better",
    "prefill_tokens_total": "lower_is_better",
    "followup_ttft_p50_ms": "lower_is_better",
    "followup_ttft_p95_ms": "lower_is_better",
    "background_sse_gap_p95_ms": "lower_is_better",
    "background_sse_gap_p99_ms": "lower_is_better",
    "tpot_qualified_throughput_tps": "higher_is_better",
    "total_output_throughput_tps": "higher_is_better",
    "parent_hit_count": "higher_is_better",
    "wait_fallthrough_total": "lower_is_better",
    "prefix_fallbacks": "lower_is_better",
    "prefix_evictions": "lower_is_better",
    "failed_requests": "lower_is_better",
}
METRIC_LABELS = {
    "reused_prompt_tokens_total": "复用 prompt tokens 总量",
    "prefill_tokens_total": "预填充 tokens 总量",
    "followup_ttft_p50_ms": "追问客户端 TTFT P50 (ms)",
    "followup_ttft_p95_ms": "追问客户端 TTFT P95 (ms)",
    "background_sse_gap_p95_ms": "背景解码流 SSE 间隔 P95 (ms)",
    "background_sse_gap_p99_ms": "背景解码流 SSE 间隔 P99 (ms)",
    "tpot_qualified_throughput_tps": "TPOT 达标吞吐 (tok/s)",
    "total_output_throughput_tps": "总输出吞吐 (tok/s)",
    "parent_hit_count": "parent_hit 计数",
    "wait_fallthrough_total": "等待落空 timeout/cancelled/revised",
    "prefix_fallbacks": "prefix_fallbacks",
    "prefix_evictions": "prefix_evictions",
    "failed_requests": "失败请求数",
    "peak_step_tokens": "peak_step_tokens（诊断指标）",
}
METRIC_DIGITS = {
    "followup_ttft_p50_ms": 2,
    "followup_ttft_p95_ms": 2,
    "background_sse_gap_p95_ms": 2,
    "background_sse_gap_p99_ms": 2,
    "tpot_qualified_throughput_tps": 4,
    "total_output_throughput_tps": 4,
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
        float(value) for value in values if finite_number(value)
    )
    if not ordered:
        return None
    index = max(1, math.ceil(len(ordered) * percent / 100.0)) - 1
    return ordered[index]


def mean(values):
    numbers = [float(value) for value in values if finite_number(value)]
    return sum(numbers) / len(numbers) if numbers else None


def messages_sha256(messages):
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def gpu_name(value):
    if isinstance(value, dict):
        name = value.get("name")
        return name.strip() if isinstance(name, str) and name.strip() else "n/a"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "n/a"


def trial_order(trial):
    """Deterministic rotation of the four arms by trial number."""
    offset = (int(trial) - 1) % len(ARMS)
    return list(ARMS[offset:] + ARMS[:offset])


def arm_specs(args):
    prefix_tokens = int(args.prefix_tokens)
    evict_policy = selected_evict_policy(args)
    return {
        "C1_base": {
            "prefix_tokens": prefix_tokens,
            "prefix_generated": False,
            "prefix_defer_ms": 0,
            "prefix_defer_v2": False,
            "step_tokens": 0,
            "prefix_evict": "lru",
        },
        "A_only": {
            "prefix_tokens": prefix_tokens,
            "prefix_generated": True,
            "prefix_defer_ms": 0,
            "prefix_defer_v2": False,
            "step_tokens": 0,
            "prefix_evict": "lru",
        },
        "AB_lru": {
            "prefix_tokens": prefix_tokens,
            "prefix_generated": True,
            "prefix_defer_ms": DEFER_MS,
            "prefix_defer_v2": True,
            "step_tokens": STEP_TOKENS,
            "prefix_evict": "lru",
        },
        "ABE_density": {
            "prefix_tokens": prefix_tokens,
            "prefix_generated": True,
            "prefix_defer_ms": DEFER_MS,
            "prefix_defer_v2": True,
            "step_tokens": STEP_TOKENS,
            "prefix_evict": evict_policy,
        },
    }


def build_config(args, *, gpu=None, fingerprints=None):
    evict_policy = selected_evict_policy(args)
    evict_tag = EVICT_POLICY_TAGS.get(evict_policy, evict_policy.upper())
    orders = {
        str(trial): trial_order(trial)
        for trial in range(1, int(args.trials) + 1)
    }
    return {
        "schema": SCHEMA,
        "out": str(args.out),
        "policy": POLICY,
        "budget": CFG_BUDGET,
        "slots": SLOTS,
        "engine_slots": ENGINE_SLOTS,
        "prefix_slots": PREFIX_SLOTS,
        "chunk_tokens": CHUNK_TOKENS,
        "prefix_align": PREFIX_ALIGN,
        "prefix_tokens": int(args.prefix_tokens),
        "trials": int(args.trials),
        "max_tokens": int(args.max_tokens),
        "tpot_target_ms": float(args.tpot_target_ms),
        "step_tokens": STEP_TOKENS,
        "defer_ms": DEFER_MS,
        "evict_policy": evict_policy,
        "evict_policy_tag": evict_tag,
        "evict_policy_label": EVICT_POLICY_LABELS.get(
            evict_policy,
            evict_policy,
        ),
        "fourth_arm_key": FOURTH_ARM_KEY,
        "order_seed": ORDER_SEED,
        "orders": orders,
        "arms": arm_specs(args),
        "arm_labels": make_arm_labels(evict_policy),
        "arm_descriptions": make_arm_descriptions(evict_policy),
        "workload": {
            "name": "ab_combined",
            "description": (
                "3 fixed-history hot multi-turn sessions (3 turns each) "
                "replayed over 3 cycles; 2 background long decode streams; "
                "same-key overlapping follow-up pairs and one-shot long-answer "
                "interference requests inserted between cycles"
            ),
            "hot_sessions": HOT_SESSIONS,
            "session_turns": SESSION_TURNS,
            "hot_cycles": HOT_CYCLES,
            "session_turn_max_tokens": SESSION_TURN_MAX_TOKENS,
            "hot_filler_repeats": list(HOT_FILLER_REPEATS),
            "background_streams": BG_COUNT,
            "background_max_tokens": BG_MAX_TOKENS,
            "parent_max_tokens": PARENT_MAX_TOKENS,
            "long_followup_max_tokens": LONG_FOLLOWUP_MAX_TOKENS,
            "short_followup_max_tokens": SHORT_FOLLOWUP_MAX_TOKENS,
            "oneshot_per_gap": ONESHOT_PER_GAP,
            "oneshot_filler_repeats": ONESHOT_FILLER_REPEATS,
            "oneshot_max_tokens": int(args.max_tokens),
            "requests_per_run": (
                BG_COUNT
                + HOT_SESSIONS * SESSION_TURNS * HOT_CYCLES
                + HOT_CYCLES * 2
                + (HOT_CYCLES - 1) * ONESHOT_PER_GAP
            ),
        },
        "gpu": gpu,
        "fingerprints": fingerprints or {},
    }


def build_session_recipes():
    """Three fixed multi-turn sessions, each with three user turns."""
    questions = (
        (
            "List the integers from 1 to 300 in order, separated by commas. "
            "Output only the list.",
            "Continue the list from 301 to 500 in order, separated by commas. "
            "Output only the numbers.",
            "Write the last 20 numbers from the previous list in reverse order, "
            "separated by commas. Output only the numbers.",
        ),
        (
            "List the integers from 1 to 250 in order, separated by commas. "
            "Output only the list.",
            "Continue the list from 251 to 450 in order, separated by commas. "
            "Output only the numbers.",
            "Write the last 15 numbers from the previous list in reverse order, "
            "separated by commas. Output only the numbers.",
        ),
        (
            "List the integers from 1 to 200 in order, separated by commas. "
            "Output only the list.",
            "Continue the list from 201 to 400 in order, separated by commas. "
            "Output only the numbers.",
            "Write the last 10 numbers from the previous list in reverse order, "
            "separated by commas. Output only the numbers.",
        ),
    )
    letters = ("h", "m", "q")
    sessions = []
    for index in range(HOT_SESSIONS):
        sid = f"S{index + 1}"
        filler = (" " + letters[index]) * HOT_FILLER_REPEATS[index]
        users = [
            filler + f"\nSession {sid} turn {turn + 1}: {question}"
            for turn, question in enumerate(questions[index])
        ]
        sessions.append(
            {
                "session": sid,
                "filler_repeats": HOT_FILLER_REPEATS[index],
                "users": users,
            }
        )
    return sessions


def build_oneshot_prompt(gap, index):
    return (
        " l" * ONESHOT_FILLER_REPEATS
        + f"\nInterference {gap + 1}-{index + 1}: List the integers from 1 to "
          "200 in order, separated by commas. Output only the numbers."
    )


def sanitized_state(state):
    if not isinstance(state, dict):
        return state
    keys = (
        "policy",
        "slots",
        "engine_slots",
        "kv_budget",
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
        "reused_prompt_tokens",
        "steps",
        "tokens",
        "peak_step_tokens",
        "step_token_budget",
        "prefix_defer_ms",
        "prefix_defer_v2",
        "prefix_limit",
        "prefix_slots",
        "prefix_generated",
        "prefix_evict",
        "prefix_evictions",
        "prefix_fallbacks",
        "prefix_alignment",
        "chunk_tokens",
        "request_timing",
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


def wait_foreground_drained(timeout=60.0, background_count=BG_COUNT):
    """Wait until only the background streams remain active."""
    return wait_until(
        lambda snapshot: (
            _int(snapshot.get("active")) <= background_count
            and _int(snapshot.get("queued")) == 0
            and _int(snapshot.get("outstanding")) <= background_count
            and _int(snapshot.get("prefix_defer_active")) == 0
        ),
        timeout=timeout,
        label="foreground request did not drain back to background streams",
    )


def check_server_config(state, arm, spec, args):
    expected = {
        "policy": POLICY,
        "kv_budget": CFG_BUDGET,
        "slots": SLOTS,
        "engine_slots": ENGINE_SLOTS,
        "prefix_limit": int(args.prefix_tokens),
        "prefix_slots": PREFIX_SLOTS,
        "prefix_alignment": CHUNK_TOKENS,
        "chunk_tokens": CHUNK_TOKENS,
        "step_token_budget": int(spec["step_tokens"]),
        "prefix_defer_ms": int(spec["prefix_defer_ms"]),
        "prefix_defer_v2": bool(spec["prefix_defer_v2"]),
        "prefix_generated": bool(spec["prefix_generated"]),
        "prefix_evict": spec["prefix_evict"],
        "request_timing": True,
    }
    actual = {key: state.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(
            f"{arm}: unexpected server configuration; "
            f"expected={expected} actual={actual}"
        )


def chat(messages, max_tokens, cache_key=None):
    """Fixed-history generation helper. Reply text stays in memory only."""
    body = {"stream": True, "messages": messages, "max_tokens": max_tokens}
    if cache_key is not None:
        body["prompt_cache_key"] = cache_key
    payload = json.dumps(body, ensure_ascii=False).encode()
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    sent = time.monotonic()
    record = {"ok": False}
    parts = []
    digest = hashlib.sha256()
    first = None
    chars = 0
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
                record["error"] = json.loads(detail).get("error", "http error")
            except ValueError:
                record["error"] = "http error"
            return record, ""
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
            content = choice.get("delta", {}).get("content") or ""
            if content:
                now = time.monotonic()
                if first is None:
                    first = now
                    record["ttft_ms"] = (first - sent) * 1000.0
                parts.append(content)
                chars += len(content)
                digest.update(content.encode())
            if "tokenflow" in chunk:
                stats = chunk["tokenflow"]
                if isinstance(stats, dict):
                    record.update(stats)
                record["finish"] = choice.get("finish_reason")
        else:
            record["error"] = "incomplete response"
    except (OSError, http.client.HTTPException, ValueError) as error:
        record["error"] = type(error).__name__
    finally:
        record["e2e_ms"] = (time.monotonic() - sent) * 1000.0
        connection.close()
    text = "".join(parts)
    record["output_sha256"] = digest.hexdigest()
    record["output_chars"] = chars
    return record, text


def parse_record(record, label, cache_expected):
    require(
        record.get("ok") is True,
        f"{label}: request failed status={record.get('status')} "
        f"error={record.get('error')}",
    )
    require(record.get("status") == 200, f"{label}: HTTP status changed")
    require(
        record.get("finish") in ("stop", "length"),
        f"{label}: invalid finish reason",
    )
    prompt = record.get("prompt")
    tokens = record.get("tokens")
    require(type(prompt) is int and prompt > 0, f"{label}: invalid prompt length")
    require(type(tokens) is int and tokens >= 1, f"{label}: invalid output length")
    reused = record.get("reused_prompt_tokens", 0)
    if cache_expected:
        require(
            "reused_prompt_tokens" in record,
            f"{label}: missing reused_prompt_tokens",
        )
    require(
        type(reused) is int and 0 <= reused < prompt,
        f"{label}: invalid reused_prompt_tokens",
    )
    if not cache_expected:
        require(reused == 0, f"{label}: cache-off request reused prefix KV")
    fed = tokens - int(record["finish"] == "length")
    require(fed >= 0, f"{label}: negative committed answer tokens")
    timing = record.get("timing_v1")
    if isinstance(timing, dict):
        require(
            timing.get("prefill_tokens") == prompt - reused,
            f"{label}: prefill_tokens != prompt - reused",
        )
        require(
            timing.get("decode_tokens") == fed,
            f"{label}: decode_tokens != model-fed answer tokens",
        )
    ttft = record.get("ttft_ms")
    require(
        isinstance(ttft, (int, float)) and math.isfinite(ttft) and ttft >= 0,
        f"{label}: missing or invalid client TTFT",
    )
    e2e = record.get("e2e_ms")
    require(
        isinstance(e2e, (int, float)) and math.isfinite(e2e) and e2e > 0,
        f"{label}: invalid client duration",
    )
    return {
        "prompt": prompt,
        "reused": reused,
        "prefill": prompt - reused,
        "tokens": tokens,
        "finish": record["finish"],
        "ttft_ms": ttft,
        "e2e_ms": e2e,
        "wait_ms": float(record.get("wait_ms", 0.0)),
        "service_ms": float(record.get("service_ms", 0.0)),
    }


def generate_histories(args):
    """Generate fixed 3-turn histories once on a cache-off server."""
    recipes = build_session_recipes()
    session_data = []
    generation_rows = []
    with instance(
        "fcfs",
        budget=CFG_BUDGET,
        slots=SLOTS,
        engine_slots=ENGINE_SLOTS,
        prefix_tokens=0,
        prefix_slots=PREFIX_SLOTS,
        prefix_align=PREFIX_ALIGN,
        prefix_generated=False,
        prefix_defer_ms=0,
        prefix_defer_v2=False,
        step_tokens=0,
        chunk_tokens=CHUNK_TOKENS,
        prefix_evict="lru",
        request_timing=True,
    ):
        state = wait_idle()
        require(state.get("slots") == SLOTS, "generation: wrong slot count")
        require(state.get("prefix_limit") == 0, "generation: prefix cache is not off")
        require(
            _int(state.get("prefix_fallbacks")) == 0,
            "generation: prefix_fallbacks != 0",
        )
        for recipe in recipes:
            sid = recipe["session"]
            messages = []
            turns = []
            for turn_index, user_text in enumerate(recipe["users"], 1):
                messages.append({"role": "user", "content": user_text})
                snapshot = [dict(message) for message in messages]
                before = wait_idle()
                record, text = chat(
                    snapshot, SESSION_TURN_MAX_TOKENS, None
                )
                parsed = parse_record(
                    record, f"generation/{sid}/turn{turn_index}", False
                )
                after = wait_idle()
                require(
                    _int(after.get("prefix_fallbacks")) == 0,
                    f"generation/{sid}/turn{turn_index}: prefix fallback",
                )
                history_sha = messages_sha256(snapshot)
                generation_rows.append(
                    {
                        "session": sid,
                        "turn": turn_index,
                        "prompt": parsed["prompt"],
                        "output_tokens": parsed["tokens"],
                        "finish": parsed["finish"],
                        "ttft_ms": round(parsed["ttft_ms"], 3),
                        "output_sha256": record["output_sha256"],
                        "output_chars": record.get("output_chars", 0),
                        "history_sha256": history_sha,
                    }
                )
                turns.append(
                    {
                        "turn": turn_index,
                        "messages": snapshot,
                        "history_sha256": history_sha,
                        "max_tokens": SESSION_TURN_MAX_TOKENS,
                        "reference_sha256": record["output_sha256"],
                    }
                )
                messages.append({"role": "assistant", "content": text})
                print(
                    f"generated fixed history: session={sid} "
                    f"turn={turn_index}/{SESSION_TURNS} "
                    f"prompt={parsed['prompt']} "
                    f"output_tokens={parsed['tokens']}",
                    flush=True,
                )
            session_data.append(
                {
                    "session": sid,
                    "filler_repeats": recipe["filler_repeats"],
                    "turns": turns,
                    "final_history_sha256": messages_sha256(messages),
                }
            )
        final = wait_idle()
        require(
            _int(final.get("prefix_fallbacks")) == 0,
            "generation: prefix fallback",
        )
        require(
            _int(final.get("idle_prefix_tokens")) == 0,
            "generation: cache-off retained idle prefix KV",
        )
    return session_data, generation_rows


def _stream_request(
    *,
    uid,
    trial,
    index,
    role,
    messages,
    max_tokens,
    cache_key=None,
    target=None,
    measure_chunks=False,
    timeout=HTTP_TIMEOUT_S,
    first_token_event=None,
):
    body = {
        "stream": True,
        "messages": messages,
        "max_tokens": int(max_tokens),
    }
    if cache_key is not None:
        body["prompt_cache_key"] = cache_key
    payload = json.dumps(body, ensure_ascii=False).encode()
    if target is not None:
        delay = float(target) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
    sent = time.monotonic()
    record = {
        "uid": uid,
        "trial": trial,
        "index": index,
        "role": role,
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
        "output_sha256": None,
        "output_chars": 0,
    }
    if measure_chunks:
        record["chunks_ms"] = []
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    first = None
    digest = hashlib.sha256()
    chars = 0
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
                        if first_token_event is not None:
                            first_token_event.set()
                    if measure_chunks:
                        record["chunks_ms"].append(
                            round((now - sent) * 1000.0, 6)
                        )
                    chars += len(content)
                    digest.update(content.encode())
                if "tokenflow" in chunk:
                    stats = chunk["tokenflow"]
                    if isinstance(stats, dict):
                        record.update(stats)
                    record["finish"] = choice.get("finish_reason")
            else:
                record["error"] = "incomplete response"
            if record["status"] == 200:
                record["output_sha256"] = digest.hexdigest()
                record["output_chars"] = chars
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


def wait_for_first_token(event, future, timeout=90.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if event.wait(0.05):
            return
        if future.done():
            record = future.result()
            if record.get("ok") is True:
                # The stream finished before the event was observed; that is
                # still a valid parent but no overlap window remains.
                return
            raise RuntimeError(
                f"parent failed before first token: status={record.get('status')} "
                f"error={record.get('error')}"
            )
    raise RuntimeError("parent did not produce a first token in time")


def finalize_request(record, t0):
    out = {}
    for key in (
        "uid",
        "index",
        "trial",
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
        "output_sha256",
        "output_chars",
        "history_sha256",
        "reference_sha256",
    ):
        if key in record:
            out[key] = _safe_value(record[key])
    if "reference_sha256" in out and out.get("output_sha256") is not None:
        out["matches_fixed_a0"] = (
            out.get("output_sha256") == out.get("reference_sha256")
        )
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


def run_overlapping_pair(
    pool,
    *,
    trial,
    gap,
    prefix_class,
    parent_prompt,
    child_prompt,
    child_limit,
    next_index,
    background_count=BG_COUNT,
):
    cache_key = f"ab-followup-g{gap}"
    parent_index = next_index()
    parent_uid = f"t{trial}-followup-g{gap}-parent"
    first_event = threading.Event()
    parent_future = pool.submit(
        _stream_request,
        uid=parent_uid,
        trial=trial,
        index=parent_index,
        role="followup_parent",
        messages=[{"role": "user", "content": parent_prompt}],
        max_tokens=PARENT_MAX_TOKENS,
        cache_key=cache_key,
        measure_chunks=False,
        first_token_event=first_event,
    )
    wait_for_first_token(first_event, parent_future)
    parent_active_at_child_send = not parent_future.done()
    child_index = next_index()
    child_future = pool.submit(
        _stream_request,
        uid=f"t{trial}-followup-g{gap}-child",
        trial=trial,
        index=child_index,
        role="followup",
        messages=[{"role": "user", "content": child_prompt}],
        max_tokens=child_limit,
        cache_key=cache_key,
        measure_chunks=False,
    )
    child_record = child_future.result()
    child_record["parent_still_active"] = parent_active_at_child_send
    child_record["prefix_class"] = prefix_class
    parent_record = parent_future.result()
    parent_record["prefix_class"] = prefix_class
    wait_foreground_drained(background_count=background_count)
    return parent_record, child_record


def run_oneshot_pair(
    pool,
    *,
    trial,
    gap,
    args,
    next_index,
    background_count=BG_COUNT,
):
    futures = []
    for index in range(ONESHOT_PER_GAP):
        futures.append(
            pool.submit(
                _stream_request,
                uid=f"t{trial}-oneshot-g{gap}-{index}",
                trial=trial,
                index=next_index(),
                role="oneshot",
                messages=[
                    {
                        "role": "user",
                        "content": build_oneshot_prompt(gap, index),
                    }
                ],
                max_tokens=int(args.max_tokens),
                cache_key=f"ab-oneshot-g{gap}-{index}",
                measure_chunks=False,
            )
        )
    records = [future.result() for future in futures]
    wait_foreground_drained(background_count=background_count)
    return records


def run_combined_workload(args, trial, arm, before, session_data):
    del arm  # arm only changes server configuration, not the deterministic plan
    t0 = time.monotonic() + 0.25
    foreground = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        background_futures = []
        for bg_index, (prompt, limit) in enumerate(MIXED_BACKGROUNDS):
            background_futures.append(
                pool.submit(
                    _stream_request,
                    uid=f"t{trial}-bg-{bg_index}",
                    trial=trial,
                    index=bg_index,
                    role="background",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=limit,
                    cache_key=None,
                    target=t0 + 0.02 * bg_index,
                    measure_chunks=True,
                )
            )
        wait_until(
            lambda snapshot: (
                _int(snapshot.get("active")) == BG_COUNT
                and _int(snapshot.get("decode_tokens"))
                >= _int(before.get("decode_tokens")) + 6
                and _int(snapshot.get("tokens"))
                >= _int(before.get("tokens")) + 2
            ),
            timeout=90.0,
            label="background decode streams did not start",
        )
        counter = [BG_COUNT]

        def next_index():
            value = counter[0]
            counter[0] += 1
            return value

        for cycle in range(HOT_CYCLES):
            for turn in range(SESSION_TURNS):
                for session_index in range(HOT_SESSIONS):
                    info = session_data[session_index]
                    turn_info = info["turns"][turn]
                    uid = (
                        f"t{trial}-hot-c{cycle}-"
                        f"{info['session']}-turn{turn + 1}"
                    )
                    future = pool.submit(
                        _stream_request,
                        uid=uid,
                        trial=trial,
                        index=next_index(),
                        role="hot",
                        messages=turn_info["messages"],
                        max_tokens=turn_info["max_tokens"],
                        cache_key=f"ab-session-{info['session']}",
                        measure_chunks=False,
                    )
                    record = future.result()
                    record["history_sha256"] = turn_info["history_sha256"]
                    record["reference_sha256"] = turn_info[
                        "reference_sha256"
                    ]
                    foreground.append(record)
                    wait_foreground_drained()
            long_pair = cycle % 2 == 0
            if long_pair:
                parent_prompt = MIXED_LONG_PARENT
                child_prompt = MIXED_LONG_FOLLOWUP
                child_limit = LONG_FOLLOWUP_MAX_TOKENS
                prefix_class = "long"
            else:
                parent_prompt = MIXED_SHORT_PARENT
                child_prompt = MIXED_SHORT_FOLLOWUP
                child_limit = SHORT_FOLLOWUP_MAX_TOKENS
                prefix_class = "short"
            parent_record, child_record = run_overlapping_pair(
                pool,
                trial=trial,
                gap=cycle,
                prefix_class=prefix_class,
                parent_prompt=parent_prompt,
                child_prompt=child_prompt,
                child_limit=child_limit,
                next_index=next_index,
            )
            foreground.extend([parent_record, child_record])
            if cycle < HOT_CYCLES - 1:
                foreground.extend(
                    run_oneshot_pair(
                        pool,
                        trial=trial,
                        gap=cycle,
                        args=args,
                        next_index=next_index,
                    )
                )
        background_records = [future.result() for future in background_futures]
    raw_records = background_records + foreground
    raw_records.sort(key=lambda record: record.get("index", 0))
    finalized = [finalize_request(record, t0) for record in raw_records]
    return finalized, segment_wall_ms(finalized)


def execute_run(trial, arm, args, specs, session_data):
    spec = specs[arm]
    with instance(
        POLICY,
        budget=CFG_BUDGET,
        slots=SLOTS,
        engine_slots=ENGINE_SLOTS,
        step_tokens=int(spec["step_tokens"]),
        chunk_tokens=CHUNK_TOKENS,
        prefix_tokens=int(spec["prefix_tokens"]),
        prefix_slots=PREFIX_SLOTS,
        prefix_align=PREFIX_ALIGN,
        request_timing=True,
        prefix_defer_ms=int(spec["prefix_defer_ms"]),
        prefix_defer_v2=bool(spec["prefix_defer_v2"]),
        prefix_generated=bool(spec["prefix_generated"]),
        prefix_evict=spec["prefix_evict"],
    ):
        state = wait_idle()
        check_server_config(state, arm, spec, args)
        before = metrics()
        requests, wall_ms = run_combined_workload(
            args, trial, arm, before, session_data
        )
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
            "idle_prefix_tokens_end": _int(after.get("idle_prefix_tokens")),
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
    tpot_target_ms=35.0,
):
    rows = list(requests or [])
    dc = dict(defer_counters or {})
    ec = dict(engine_counters or {})
    total = len(rows)
    successful = [row for row in rows if row.get("ok") is True]
    failed = [row for row in rows if row.get("ok") is not True]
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
    prefill_request_sum = 0
    for row in successful:
        tokens_value = row.get("tokens")
        tokens = _int(tokens_value) if finite_number(tokens_value) else 0
        tokens = max(0, tokens)
        visible_total += tokens
        prompt = row.get("prompt")
        reused = row.get("reused_prompt_tokens", 0)
        if finite_number(prompt) and finite_number(reused):
            prefill_request_sum += max(0, _int(prompt) - _int(reused))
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

    followups = [row for row in rows if row.get("role") == "followup"]
    followup_ttft = ttft_values(followups)
    hot_rows = [row for row in rows if row.get("role") == "hot"]
    hot_ttft = ttft_values(hot_rows)
    oneshot_rows = [row for row in rows if row.get("role") == "oneshot"]
    oneshot_ttft = ttft_values(oneshot_rows)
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
        _int(row.get("reused_prompt_tokens")) for row in successful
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
    parent_hit_rate_defer = (
        rnd(float(parent_hits) / defer_events, 6)
        if defer_events
        else None
    )
    prefill_engine_total = _int(ec.get("prefill_tokens"))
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
        "hot_requests": len(hot_rows),
        "hot_ttft_p50_ms": rnd(quantile(hot_ttft, 50), 3),
        "hot_ttft_p95_ms": rnd(quantile(hot_ttft, 95), 3),
        "oneshot_requests": len(oneshot_rows),
        "oneshot_ttft_p50_ms": rnd(quantile(oneshot_ttft, 50), 3),
        "oneshot_ttft_p95_ms": rnd(quantile(oneshot_ttft, 95), 3),
        "all_client_ttft_p50_ms": rnd(quantile(all_ttft, 50), 3),
        "all_client_ttft_p95_ms": rnd(quantile(all_ttft, 95), 3),
        "reused_prompt_tokens_total": reused_total,
        "reused_prompt_tokens_mean": reused_mean,
        "prefill_tokens_total": prefill_engine_total,
        "prefill_tokens_request_sum": prefill_request_sum,
        "decode_tokens_total": _int(ec.get("decode_tokens")),
        "prefix_lookups": _int(ec.get("prefix_lookups")),
        "prefix_hits": _int(ec.get("prefix_hits")),
        "prefix_evictions": _int(ec.get("prefix_evictions")),
        "prefix_fallbacks": _int(ec.get("prefix_fallbacks")),
        "defer_event_requests": defer_events,
        "parent_hit_count": parent_hits,
        "parent_hit_rate": parent_hit_rate,
        "parent_hit_rate_over_followups": (
            rnd(float(parent_hits) / len(followups), 6)
            if followups
            else None
        ),
        "parent_hit_rate_over_defer_events": parent_hit_rate_defer,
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


def reduction_pct(baseline, candidate, direction):
    if not finite_number(baseline) or not finite_number(candidate):
        return None
    base = float(baseline)
    value = float(candidate)
    if abs(base) < 1e-12:
        if abs(value) < 1e-12:
            return 0.0
        if direction == "higher_is_better":
            return 100.0 if value > base else -100.0
        return 100.0 if value < base else -100.0
    if direction == "higher_is_better":
        return (value - base) / abs(base) * 100.0
    return (base - value) / abs(base) * 100.0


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


def annotate_comparison(candidate, baseline, is_baseline=False):
    deltas = {}
    reductions = {}
    adverse_flags = {}
    regressions = []
    for metric, direction in REGRESSION_DIRECTIONS.items():
        base_value = baseline.get(metric)
        cand_value = candidate.get(metric)
        if finite_number(base_value) and finite_number(cand_value):
            delta = rounded_value(float(cand_value) - float(base_value), 6)
            reduction = reduction_pct(base_value, cand_value, direction)
            reduction = rounded_value(reduction, 6)
        else:
            delta = None
            reduction = None
        deltas[metric] = delta
        reductions[metric] = reduction
        adverse = bool(
            not is_baseline
            and is_adverse(cand_value, base_value, direction)
        )
        adverse_flags[metric] = adverse
        if adverse:
            regressions.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "delta": delta,
                    "reduction_pct": reduction,
                }
            )
    return {
        "is_baseline": bool(is_baseline),
        "baseline_arm": "C1_base",
        "delta_vs_c1_base": deltas,
        "reduction_pct_vs_c1_base": reductions,
        "adverse_flags": adverse_flags,
        "regressions": regressions,
    }


def rounded_value(value, digits=6):
    return rnd(value, digits)


def compute_sha256_agreement(runs):
    by_key = {
        (int(run.get("trial", 0)), run.get("arm")): run
        for run in runs
    }
    trials = sorted(
        {int(run.get("trial", 0)) for run in runs if "trial" in run}
    )
    by_trial = {}
    aggregate_counts = {
        arm: {"matches": 0, "compared": 0} for arm in ARMS
    }
    fixed_counts = {
        arm: {"matches": 0, "compared": 0} for arm in ARMS
    }
    for trial in trials:
        baseline_run = by_key.get((trial, "C1_base")) or {}
        baseline_map = {}
        for row in baseline_run.get("requests") or []:
            if row.get("ok") is True and row.get("output_sha256"):
                baseline_map[row.get("uid")] = row.get("output_sha256")
        by_trial[str(trial)] = {}
        for arm in ARMS:
            run = by_key.get((trial, arm)) or {}
            rows = run.get("requests") or []
            matched = 0
            compared = 0
            for row in rows:
                uid = row.get("uid")
                if uid not in baseline_map:
                    continue
                compared += 1
                same = (
                    row.get("ok") is True
                    and row.get("output_sha256") is not None
                    and row.get("output_sha256") == baseline_map[uid]
                )
                row["matches_c1_base"] = bool(same)
                if same:
                    matched += 1
                reference = row.get("reference_sha256")
                if reference is not None:
                    fixed_counts[arm]["compared"] += 1
                    if row.get("output_sha256") == reference:
                        fixed_counts[arm]["matches"] += 1
            aggregate_counts[arm]["matches"] += matched
            aggregate_counts[arm]["compared"] += compared
            by_trial[str(trial)][arm] = {
                "matches": matched,
                "compared": compared,
                "agreement": (
                    rnd(float(matched) / compared, 6)
                    if compared
                    else None
                ),
            }
    by_arm = {}
    for arm in ARMS:
        matched = aggregate_counts[arm]["matches"]
        compared = aggregate_counts[arm]["compared"]
        by_arm[arm] = {
            "matches": matched,
            "compared": compared,
            "agreement": (
                rnd(float(matched) / compared, 6) if compared else None
            ),
        }
    fixed_reference = {}
    for arm in ARMS:
        matched = fixed_counts[arm]["matches"]
        compared = fixed_counts[arm]["compared"]
        fixed_reference[arm] = {
            "matches": matched,
            "compared": compared,
            "agreement": (
                rnd(float(matched) / compared, 6) if compared else None
            ),
        }
    return {
        "reference_arm": "C1_base",
        "by_arm": by_arm,
        "by_trial": by_trial,
        "fixed_history_reference": fixed_reference,
    }


def build_counterexamples(by_arm, by_trial, comparisons, runs):
    entries = []
    for arm in ARMS:
        if arm == "C1_base":
            continue
        comparison = comparisons.get(arm) or {}
        baseline_metrics = by_arm.get("C1_base") or {}
        candidate_metrics = by_arm.get(arm) or {}
        for regression in comparison.get("regressions") or []:
            metric = regression.get("metric")
            entries.append(
                {
                    "type": "metric_regression",
                    "scope": "aggregate",
                    "trial": None,
                    "arm": arm,
                    "contrast": f"{arm} - C1_base",
                    "baseline": "C1_base",
                    "metric": metric,
                    "direction": regression.get("direction"),
                    "baseline_value": baseline_metrics.get(metric),
                    "comparison_value": candidate_metrics.get(metric),
                    "delta": regression.get("delta"),
                    "reduction_pct": regression.get("reduction_pct"),
                }
            )
    trial_keys = sorted(
        by_trial,
        key=lambda key: int(key) if str(key).isdigit() else str(key),
    )
    for trial_key in trial_keys:
        trial_arms = by_trial.get(trial_key) or {}
        baseline = trial_arms.get("C1_base") or {}
        trial_number = (
            int(trial_key) if str(trial_key).isdigit() else trial_key
        )
        for arm in ARMS:
            if arm == "C1_base":
                continue
            candidate = trial_arms.get(arm) or {}
            for metric, direction in REGRESSION_DIRECTIONS.items():
                base_value = baseline.get(metric)
                cand_value = candidate.get(metric)
                if is_adverse(cand_value, base_value, direction):
                    entries.append(
                        {
                            "type": "metric_regression",
                            "scope": "trial",
                            "trial": trial_number,
                            "arm": arm,
                            "contrast": f"{arm} - C1_base",
                            "baseline": "C1_base",
                            "metric": metric,
                            "direction": direction,
                            "baseline_value": base_value,
                            "comparison_value": cand_value,
                            "delta": _difference(cand_value, base_value),
                            "reduction_pct": rounded_value(
                                reduction_pct(base_value, cand_value, direction),
                                6,
                            ),
                        }
                    )
    for run in runs:
        metric_block = run.get("metrics") or {}
        wait_total = _int(metric_block.get("wait_fallthrough_total"))
        if wait_total > 0:
            entries.append(
                {
                    "type": "wait_fallthrough",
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
                }
            )
        failed = _int(metric_block.get("failed_requests"))
        if failed > 0:
            errors = Counter(
                str(row.get("error") or "unknown")
                for row in (run.get("requests") or [])
                if row.get("ok") is not True
            )
            entries.append(
                {
                    "type": "request_failure",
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
                }
            )
    type_counts = Counter(str(entry.get("type")) for entry in entries)
    return {
        "entries": entries,
        "counts": {
            "total": len(entries),
            "metric_regression": type_counts.get("metric_regression", 0),
            "wait_fallthrough": type_counts.get("wait_fallthrough", 0),
            "request_failure": type_counts.get("request_failure", 0),
        },
        "regression_metrics_by_arm": {
            arm: [
                regression.get("metric")
                for regression in (
                    (comparisons.get(arm) or {}).get("regressions") or []
                )
            ]
            for arm in ARMS
            if arm != "C1_base"
        },
    }


def build_summary(config, generation, runs):
    tpot_target = float(
        config.get("tpot_target_ms", 35.0)
    )
    by_arm = {}
    for arm in ARMS:
        arm_runs = [run for run in runs if run.get("arm") == arm]
        if arm_runs:
            by_arm[arm] = aggregate_runs(arm_runs, tpot_target)
        else:
            by_arm[arm] = compute_metrics([], 0.0, {}, {}, 0, tpot_target)
    trial_values = sorted(
        {int(run.get("trial", 0)) for run in runs if "trial" in run}
    )
    by_trial = {}
    for trial in trial_values:
        by_trial[str(trial)] = {}
        for arm in ARMS:
            run = next(
                (
                    candidate
                    for candidate in runs
                    if int(candidate.get("trial", 0)) == trial
                    and candidate.get("arm") == arm
                ),
                None,
            )
            if run is None:
                by_trial[str(trial)][arm] = compute_metrics(
                    [], 0.0, {}, {}, 0, tpot_target
                )
            else:
                by_trial[str(trial)][arm] = (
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
    comparisons = {
        arm: annotate_comparison(
            by_arm.get(arm) or {},
            by_arm.get("C1_base") or {},
            is_baseline=(arm == "C1_base"),
        )
        for arm in ARMS
    }
    sha_agreement = compute_sha256_agreement(runs)
    counterexamples = build_counterexamples(
        by_arm, by_trial, comparisons, runs
    )
    generation_summary = {
        "requests": len(generation.get("rows") or []),
        "sessions": HOT_SESSIONS,
        "turns_per_session": SESSION_TURNS,
        "prompt_tokens_total": sum(
            int(row.get("prompt", 0))
            for row in (generation.get("rows") or [])
        ),
        "output_tokens_total": sum(
            int(row.get("output_tokens", 0))
            for row in (generation.get("rows") or [])
        ),
        "rows": generation.get("rows") or [],
    }
    return {
        "schema": config.get("schema", SCHEMA),
        "generated_at": time.strftime(
            "%Y-%m-%d %H:%M:%S UTC", time.gmtime()
        ),
        "config": config,
        "generation": generation_summary,
        "by_arm": by_arm,
        "by_trial": by_trial,
        "comparisons": comparisons,
        "sha256_agreement": sha_agreement,
        "counterexamples": counterexamples,
        "runs": runs,
    }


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


def fmt_int(value):
    if value is None:
        return "n/a"
    if not finite_number(value):
        return str(value)
    return f"{int(round(float(value))):,d}"


def fmt_delta(value, digits=2):
    if value is None or not finite_number(value):
        return "n/a"
    if abs(float(value)) <= 1e-9:
        return f"{0:.{digits}f}" if digits else "0"
    sign = "+" if float(value) > 0 else ""
    if digits == 0:
        return f"{sign}{float(value):.0f}"
    return f"{sign}{float(value):.{digits}f}"


def fmt_pct(value):
    if value is None or not finite_number(value):
        return "n/a"
    if abs(float(value)) <= 1e-9:
        return "0.0%"
    return f"{float(value):+.1f}%"


def fmt_rate_pct(value):
    if value is None or not finite_number(value):
        return "n/a"
    return f"{float(value):.1f}%"


def render_report(summary):
    config = summary.get("config") or {}
    by_arm = summary.get("by_arm") or {}
    comparisons = summary.get("comparisons") or {}
    sha = summary.get("sha256_agreement") or {}
    sha_by_arm = sha.get("by_arm") or {}
    counter = summary.get("counterexamples") or {}
    entries = counter.get("entries") or []
    generation = summary.get("generation") or {}
    arm_configs = config.get("arms") or {}
    evict_policy = config.get("evict_policy")
    if not evict_policy:
        evict_policy = (
            (arm_configs.get(FOURTH_ARM_KEY) or {}).get("prefix_evict")
            or "density"
        )
    evict_tag = EVICT_POLICY_TAGS.get(evict_policy, evict_policy.upper())
    evict_label = EVICT_POLICY_LABELS.get(evict_policy, evict_policy)
    lines = [
        f"# A+B+{evict_tag} 全栈综合对照基准报告 / "
        f"A+B+{evict_tag} Combined-Stack Benchmark Report",
        "",
        f"生成时间 / Generated: {summary.get('generated_at')}",
        f"第四组淘汰策略 / Fourth-arm eviction policy: "
        f"**{evict_label}** (`{evict_policy}`, arm key `{FOURTH_ARM_KEY}`)",
        "",
        "本报告与 `summary.json` 不包含任何提示词原文或模型输出原文；"
        "只保留统计、长度、耗时、吞吐、复用/淘汰/等待计数、SSE 事件字段与 "
        "SHA256 摘要。所有单项退化反例均原样列出，不预设全栈组合一定在所有"
        "指标上胜出。",
        "",
        "## 运行配置 / Configuration",
        "",
        "|项 Item|值 Value|",
        "|---|---|",
        f"|schema|{config.get('schema')}|",
        f"|输出目录 out|`{config.get('out')}`|",
        f"|调度策略 policy|{config.get('policy')}|",
        f"|KV 预算 budget|{config.get('budget')}|",
        f"|slots / engine_slots / prefix_slots|"
        f"{config.get('slots')} / {config.get('engine_slots')} / "
        f"{config.get('prefix_slots')}|",
        f"|chunk_tokens / prefix_alignment|"
        f"{config.get('chunk_tokens')} / {config.get('chunk_tokens')}|",
        f"|prefix_tokens（紧预算）|{config.get('prefix_tokens')}|",
        f"|轮数 trials|{config.get('trials')}|",
        f"|一次性长回答 max_tokens|{config.get('max_tokens')}|",
        f"|TPOT 达标阈值 T (ms)|{fmt(config.get('tpot_target_ms'), 3)}|",
        f"|第四组淘汰策略 fourth-arm prefix_evict|"
        f"{evict_policy} ({evict_label})|",
        f"|GPU|{gpu_name(config.get('gpu'))}|",
        "",
        "### 四组配置 / Arms",
        "",
        "|组 Arm|prefix_generated (A)|prefix_defer_ms|prefix_defer_v2 (B)|"
        f"step_tokens (B)|prefix_evict ({evict_tag})|说明 Description|",
        "|---|---:|---:|---|---:|---|---|",
    ]
    arm_labels = config.get("arm_labels") or make_arm_labels(evict_policy)
    for arm in ARMS:
        spec = arm_configs.get(arm) or {}
        lines.append(
            f"|{arm}|{spec.get('prefix_generated', 'n/a')}|"
            f"{spec.get('prefix_defer_ms', 'n/a')}|"
            f"{spec.get('prefix_defer_v2', 'n/a')}|"
            f"{spec.get('step_tokens', 'n/a')}|"
            f"{spec.get('prefix_evict', 'n/a')}|"
            f"{arm_labels.get(arm, arm)}|"
        )
    lines.extend(
        [
            "",
            "所有组固定 `fcfs`、`slots=4`、`prefix_slots=6`、"
            "`chunk_tokens=64`、`budget=8192`，每组使用独立服务实例避免跨组"
            "缓存与计数器残留。",
            "",
            "### 确定性轮换顺序 / Deterministic arm rotation",
            "",
            "|轮次 Trial|组顺序 Order|",
            "|---|---|",
        ]
    )
    orders = config.get("orders") or {}
    for trial_key in sorted(
        orders,
        key=lambda key: int(key) if str(key).isdigit() else str(key),
    ):
        lines.append(f"|{trial_key}|{' -> '.join(orders[trial_key])}|")
    workload = config.get("workload") or {}
    lines.extend(
        [
            "",
            "## 复合负载设计 / Combined workload",
            "",
            f"- 固定历史：{generation.get('sessions', 'n/a')} 个高频多轮会话，"
            f"每会话 {generation.get('turns_per_session', 'n/a')} 轮，"
            f"先在关闭缓存的实例上生成（请求 {generation.get('requests', 'n/a')} 次，"
            f"prompt tokens={generation.get('prompt_tokens_total', 'n/a')}，"
            f"output tokens={generation.get('output_tokens_total', 'n/a')}），"
            "随后四组回放完全相同的消息历史。"
            " / Fixed histories are generated once with the cache off, then "
            "every arm replays the same messages.",
            f"- 背景流：{workload.get('background_streams', 'n/a')} 条长解码流贯穿回放"
            f"（每条 max_tokens={workload.get('background_max_tokens', 'n/a')}），"
            "记录非空 SSE 间隔。",
            f"- 同键重叠追问：多轮轮次间穿插 {workload.get('hot_cycles', 'n/a')} 组"
            "同键 parent/child 追问（parent 进入解码后发送 child），"
            "激发 Feature B V2 defer 与 parent_hit。",
            f"- 一次性长回答干扰：在多轮间隙并发插入 "
            f"{max(0, int(workload.get('hot_cycles', 0)) - 1)} 批 x "
            f"{workload.get('oneshot_per_gap', 'n/a')} 条一次性长回答请求"
            f"（max_tokens={workload.get('oneshot_max_tokens', 'n/a')}），"
            "在紧预算 "
            f"{config.get('prefix_tokens')} 下激发 Phase 3 "
            f"{evict_label} 淘汰保护高频会话。",
            f"- 每次运行请求数：{workload.get('requests_per_run', 'n/a')}。",
            "",
            "## 1. 汇总指标 / Aggregate metrics",
            "",
            "|组 Arm|成功/总请求|复用 reused|预填充 prefill|追问 TTFT P50|"
            "追问 TTFT P95|背景 SSE P95|背景 SSE P99|TPOT 达标吞吐|总吞吐|"
            "淘汰 evictions|回退 fallbacks|parent_hit|等待落空|peak_step_tokens|"
            "SHA256 与 C1_base 一致率|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = by_arm.get(arm) or {}
        sha_block = sha_by_arm.get(arm) or {}
        sha_text = (
            f"{100.0 * sha_block.get('agreement'):.1f}% "
            f"({sha_block.get('matches')}/{sha_block.get('compared')})"
            if finite_number(sha_block.get("agreement"))
            else "n/a"
        )
        lines.append(
            f"|{arm}|{fmt_int(block.get('successful_requests'))}/"
            f"{fmt_int(block.get('requests_total'))}|"
            f"{fmt_int(block.get('reused_prompt_tokens_total'))}|"
            f"{fmt_int(block.get('prefill_tokens_total'))}|"
            f"{fmt(block.get('followup_ttft_p50_ms'))}|"
            f"{fmt(block.get('followup_ttft_p95_ms'))}|"
            f"{fmt(block.get('background_sse_gap_p95_ms'))}|"
            f"{fmt(block.get('background_sse_gap_p99_ms'))}|"
            f"{fmt(block.get('tpot_qualified_throughput_tps'), 3)}|"
            f"{fmt(block.get('total_output_throughput_tps'), 3)}|"
            f"{fmt_int(block.get('prefix_evictions'))}|"
            f"{fmt_int(block.get('prefix_fallbacks'))}|"
            f"{fmt_int(block.get('parent_hit_count'))} / "
            f"{fmt(block.get('parent_hit_rate'), 4)}|"
            f"{fmt_int(block.get('wait_fallthrough_total'))}|"
            f"{fmt_int(block.get('peak_step_tokens'))}|"
            f"{sha_text}|"
        )
    lines.extend(
        [
            "",
            "说明：TPOT 达标吞吐 = 成功请求中 `tpot_ms <= T` 且可见输出 token >= 2 "
            "的可见 token 总量 / 整段墙钟时间；不足 2 个可见 token 的请求不计入达标。"
            "背景 SSE 间隔为背景流非空文本增量的相邻时间差 P95/P99。"
            " `parent_hit_rate` 以追问请求数为分母（无追问时退回 defer 事件数）。"
            " `wait_fallthrough_total = prefix_defer_timeout + "
            "prefix_defer_cancelled + prefix_defer_revised`。"
            " `peak_step_tokens` 为诊断指标，不参与方向性退化判定。",
            "",
            "## 2. 相对 C1_base 的增量与退化标记 / Deltas vs C1_base",
            "",
            "|组 Arm|Δreused|Δprefill|Δ追问P50|Δ追问P95|Δ背景P95|Δ背景P99|"
            "ΔTPOT吞吐|Δ总吞吐|Δparent_hit|Δ等待落空|Δevictions|"
            "复用变化%|预填充变化%|退化指标数|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        comparison = comparisons.get(arm) or {}
        deltas = comparison.get("delta_vs_c1_base") or {}
        reductions = comparison.get("reduction_pct_vs_c1_base") or {}
        lines.append(
            f"|{arm}|{fmt_delta(deltas.get('reused_prompt_tokens_total'), 0)}|"
            f"{fmt_delta(deltas.get('prefill_tokens_total'), 0)}|"
            f"{fmt_delta(deltas.get('followup_ttft_p50_ms'), 2)}|"
            f"{fmt_delta(deltas.get('followup_ttft_p95_ms'), 2)}|"
            f"{fmt_delta(deltas.get('background_sse_gap_p95_ms'), 2)}|"
            f"{fmt_delta(deltas.get('background_sse_gap_p99_ms'), 2)}|"
            f"{fmt_delta(deltas.get('tpot_qualified_throughput_tps'), 3)}|"
            f"{fmt_delta(deltas.get('total_output_throughput_tps'), 3)}|"
            f"{fmt_delta(deltas.get('parent_hit_count'), 0)}|"
            f"{fmt_delta(deltas.get('wait_fallthrough_total'), 0)}|"
            f"{fmt_delta(deltas.get('prefix_evictions'), 0)}|"
            f"{fmt_pct(reductions.get('reused_prompt_tokens_total'))}|"
            f"{fmt_pct(reductions.get('prefill_tokens_total'))}|"
            f"{len(comparison.get('regressions') or [])}|"
        )
    lines.extend(
        [
            "",
            "说明：Δ = 候选 − C1_base；变化% 已按指标方向归一化，正值为改善、"
            "负值为退化。逐轮结果和各请求数值见 `summary.json`。",
            "",
            "## 3. 逐轮结果 / Per-trial metrics",
            "",
            "|轮次 Trial|组 Arm|复用 reused|预填充 prefill|追问 TTFT P50|"
            "追问 TTFT P95|背景 SSE P95|TPOT 达标吞吐|淘汰 evictions|"
            "parent_hit|等待落空|peak_step_tokens|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    by_trial = summary.get("by_trial") or {}
    for trial_key in sorted(
        by_trial,
        key=lambda key: int(key) if str(key).isdigit() else str(key),
    ):
        trial_arms = by_trial.get(trial_key) or {}
        for arm in ARMS:
            block = trial_arms.get(arm) or {}
            lines.append(
                f"|{trial_key}|{arm}|"
                f"{fmt_int(block.get('reused_prompt_tokens_total'))}|"
                f"{fmt_int(block.get('prefill_tokens_total'))}|"
                f"{fmt(block.get('followup_ttft_p50_ms'))}|"
                f"{fmt(block.get('followup_ttft_p95_ms'))}|"
                f"{fmt(block.get('background_sse_gap_p95_ms'))}|"
                f"{fmt(block.get('tpot_qualified_throughput_tps'), 3)}|"
                f"{fmt_int(block.get('prefix_evictions'))}|"
                f"{fmt_int(block.get('parent_hit_count'))}|"
                f"{fmt_int(block.get('wait_fallthrough_total'))}|"
                f"{fmt_int(block.get('peak_step_tokens'))}|"
            )
    lines.extend(
        [
            "",
            "## 4. 输出 SHA256 一致率 / Output SHA256 agreement",
            "",
            "|组 Arm|与同轮 C1_base 一致|比较请求数|一致率|"
            "与固定历史参考一致|参考比较数|固定参考一致率|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    fixed_sha = sha.get("fixed_history_reference") or {}
    for arm in ARMS:
        block = sha_by_arm.get(arm) or {}
        fixed = fixed_sha.get(arm) or {}
        lines.append(
            f"|{arm}|{fmt_int(block.get('matches'))}|"
            f"{fmt_int(block.get('compared'))}|"
            f"{fmt_rate_pct(100.0 * block.get('agreement') if finite_number(block.get('agreement')) else None)}|"
            f"{fmt_int(fixed.get('matches'))}|"
            f"{fmt_int(fixed.get('compared'))}|"
            f"{fmt_rate_pct(100.0 * fixed.get('agreement') if finite_number(fixed.get('agreement')) else None)}|"
        )
    lines.extend(
        [
            "",
            "说明：与 C1_base 一致率按同轮同 `uid` 请求比较；候选失败或缺少摘要时"
            "计入不一致。固定历史参考一致率为热点会话回放输出与 A0 生成时参考摘要"
            "的对比。贪心解码在缓存复用与重新预填充之间可能存在浮点归约差异，"
            "因此如实记录而不强行要求 100%。",
            "",
            "## 5. 退化反例清单（全部保留） / Honest counterexamples",
            "",
            f"- 反例条目总数：{counter.get('counts', {}).get('total', len(entries))}"
            f"（metric_regression={counter.get('counts', {}).get('metric_regression', 0)}, "
            f"wait_fallthrough={counter.get('counts', {}).get('wait_fallthrough', 0)}, "
            f"request_failure={counter.get('counts', {}).get('request_failure', 0)}）。",
            "- 判定方向：reused / throughput / parent_hit 越高越好；prefill、"
            "TTFT、背景 SSE 间隔、淘汰/回退、等待落空、失败数越低越好。"
            "`peak_step_tokens` 为诊断字段，不参与此清单。",
            "",
        ]
    )
    regressions = [
        entry
        for entry in entries
        if entry.get("type") == "metric_regression"
    ]
    if regressions:
        lines.extend(
            [
                "|范围 Scope|轮次 Trial|组 Arm|指标 Metric|方向 Direction|"
                "C1_base 值|候选值|差值 Delta|变化% Reduction|",
                "|---|---:|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for entry in regressions:
            metric = entry.get("metric")
            digits = METRIC_DIGITS.get(metric, 2)
            trial = entry.get("trial")
            lines.append(
                f"|{entry.get('scope')}|"
                f"{'n/a' if trial is None else trial}|"
                f"{entry.get('arm')}|"
                f"{METRIC_LABELS.get(metric, metric)}|"
                f"{entry.get('direction')}|"
                f"{fmt(entry.get('baseline_value'), digits)}|"
                f"{fmt(entry.get('comparison_value'), digits)}|"
                f"{fmt_delta(entry.get('delta'), digits)}|"
                f"{fmt_pct(entry.get('reduction_pct'))}|"
            )
    else:
        lines.append(
            "- 在预设指标方向与容差内，本次数据未检测到指标负向变化。"
        )
    waits = [
        entry
        for entry in entries
        if entry.get("type") == "wait_fallthrough"
    ]
    failures = [
        entry
        for entry in entries
        if entry.get("type") == "request_failure"
    ]
    lines.extend(["", "### 等待落空 / Wait fallthrough", ""])
    if waits:
        lines.extend(
            [
                "|轮次 Trial|组 Arm|timeout|cancelled|revised|completed|合计|",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for entry in waits:
            lines.append(
                f"|{entry.get('trial')}|{entry.get('arm')}|"
                f"{entry.get('timeout')}|{entry.get('cancelled')}|"
                f"{entry.get('revised')}|{entry.get('completed')}|"
                f"{entry.get('wait_fallthrough_total')}|"
            )
    else:
        lines.append("- 本次数据未记录到 timeout/cancelled/revised 等待落空。")
    lines.extend(["", "### 超时与失败请求 / Failures", ""])
    if failures:
        lines.extend(
            [
                "|轮次 Trial|组 Arm|失败数|超时数|错误类型计数|",
                "|---:|---|---:|---:|---|",
            ]
        )
        for entry in failures:
            errors = entry.get("errors") or {}
            error_text = ", ".join(
                f"{key}:{value}" for key, value in sorted(errors.items())
            )
            lines.append(
                f"|{entry.get('trial')}|{entry.get('arm')}|"
                f"{entry.get('failed_requests')}|"
                f"{entry.get('timeout_requests')}|{error_text}|"
            )
    else:
        lines.append("- 本次数据未记录到超时或失败请求。")
    lines.extend(
        [
            "",
            "## 6. 校验与复算 / Validation and reproduction",
            "",
            "- 每组启动后校验 `/metrics` 的 policy、kv_budget、slots、"
            "engine_slots、prefix_limit、prefix_slots、chunk_tokens、"
            "step_token_budget、prefix_defer_ms、prefix_defer_v2、"
            "prefix_generated、prefix_evict 与预期一致。",
            "- 每条固定历史生成请求校验 `ok==True`、`status==200`、"
            "`reused_prompt_tokens==0`、`prefill_tokens == prompt - reused`。",
            "- 每次运行结束后 `wait_idle` 校验后台与前台请求全部收敛，"
            "并记录 `defer_conservation_ok`（退出计数守恒）。",
            "- 复算命令：",
            "",
            "~~~bash",
            f"python3 tools/ab_combined_bench.py --out {config.get('out')} "
            f"--trials {config.get('trials')} "
            f"--prefix-tokens {config.get('prefix_tokens')} "
            f"--max-tokens {config.get('max_tokens')} "
            f"--tpot-target-ms {config.get('tpot_target_ms')} "
            f"--evict-policy {evict_policy}",
            "~~~",
            "",
            "- 绘图命令：",
            "",
            "~~~bash",
            f"python3 tools/plot_ab_combined.py {config.get('out')}",
            "~~~",
            "",
            "- 离线 `--self-test` 与 `py_compile` 不启动 GPU 服务；真实运行按 "
            "`docs/usage.md` 准备模型与 `build/tokenflow`。",
            "- 详细逐请求数值、SSE 间隔数组、SSE 事件字段和全部反例条目见 "
            "`summary.json`；其中不含提示词或模型回复原文。",
            "",
        ]
    )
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


def synthetic_runs(args):
    """Build deterministic synthetic runs for offline logic smoke tests."""
    specs = arm_specs(args)
    runs = []
    for trial in range(1, int(args.trials) + 1):
        for arm_index, arm in enumerate(ARMS):
            spec = specs[arm]
            base = arm_index
            reused_hot = 180 + 90 * base + 5 * (trial - 1)
            bg_gap = 22.0 + 0.5 * base - 0.2 * (trial - 1)
            ttft_p50 = 140.0 - 8.0 * base + 1.5 * (trial - 1)
            ttft_p95 = 210.0 - 12.0 * base + 2.0 * (trial - 1)
            if arm == "ABE_density":
                # Deliberate small regression so the honest counterexample
                # path and the Panel C annotation are exercised.
                bg_gap += 3.5
            tpot_tps = 38.0 + 2.5 * base
            peak = STEP_TOKENS if spec["step_tokens"] else 0
            requests = []
            index = 0
            for bg in range(BG_COUNT):
                gaps = [bg_gap + 0.1 * ((bg + k + trial) % 3) for k in range(12)]
                requests.append(
                    {
                        "uid": f"t{trial}-bg-{bg}",
                        "index": index,
                        "trial": trial,
                        "role": "background",
                        "ok": True,
                        "status": 200,
                        "finish": "length",
                        "prompt": 360,
                        "tokens": 48,
                        "ttft_ms": 45.0,
                        "tpot_ms": 24.0,
                        "e2e_ms": 1800.0,
                        "wait_ms": 0.0,
                        "service_ms": 1790.0,
                        "reused_prompt_tokens": 0,
                        "output_sha256": f"{trial:02d}00{index:04d}" * 4,
                        "sent_ms": 20.0 * bg,
                        "ended_ms": 1800.0 + 20.0 * bg,
                        "chunk_count": 13,
                        "chunk_gaps_ms": gaps,
                    }
                )
                index += 1
            for session in range(1, HOT_SESSIONS + 1):
                for turn in range(1, SESSION_TURNS + 1):
                    reused = reused_hot if (turn > 1 or arm != "C1_base") else 60
                    if arm == "C1_base" and turn > 1:
                        reused = 60
                    prompt = 420 + 40 * session + 20 * turn
                    requests.append(
                        {
                            "uid": f"t{trial}-hot-c0-S{session}-turn{turn}",
                            "index": index,
                            "trial": trial,
                            "role": "hot",
                            "ok": True,
                            "status": 200,
                            "finish": "length",
                            "prompt": prompt,
                            "tokens": 24,
                            "ttft_ms": ttft_p50 - 10.0,
                            "tpot_ms": 26.0,
                            "e2e_ms": 900.0,
                            "wait_ms": 0.0,
                            "service_ms": 880.0,
                            "reused_prompt_tokens": reused,
                            "output_sha256": f"{trial:02d}00{index:04d}" * 4,
                            "reference_sha256": f"{trial:02d}00{index:04d}" * 4,
                            "sent_ms": 100.0 + index * 30.0,
                            "ended_ms": 1000.0 + index * 30.0,
                        }
                    )
                    index += 1
            for gap in range(HOT_CYCLES):
                parent_event = {
                    "reason": "completed" if spec["prefix_defer_ms"] else "none",
                    "defer_ms": 80.0 if spec["prefix_defer_ms"] else 0.0,
                    "overrun_ms": 0.0,
                    "parent_hit": False,
                }
                child_event = {
                    "reason": "completed" if spec["prefix_defer_ms"] else "none",
                    "defer_ms": 90.0 if spec["prefix_defer_ms"] else 0.0,
                    "overrun_ms": 0.0,
                    "parent_hit": bool(spec["prefix_defer_ms"]),
                }
                requests.append(
                    {
                        "uid": f"t{trial}-followup-g{gap}-parent",
                        "index": index,
                        "trial": trial,
                        "role": "followup_parent",
                        "ok": True,
                        "status": 200,
                        "finish": "length",
                        "prompt": 420,
                        "tokens": 12,
                        "ttft_ms": ttft_p50 + 15.0,
                        "tpot_ms": 27.0,
                        "e2e_ms": 700.0,
                        "wait_ms": 0.0,
                        "service_ms": 690.0,
                        "reused_prompt_tokens": 0,
                        "prefix_defer_v1": parent_event,
                        "output_sha256": f"{trial:02d}00{index:04d}" * 4,
                        "sent_ms": 3200.0 + gap * 100.0,
                        "ended_ms": 3900.0 + gap * 100.0,
                    }
                )
                index += 1
                requests.append(
                    {
                        "uid": f"t{trial}-followup-g{gap}-child",
                        "index": index,
                        "trial": trial,
                        "role": "followup",
                        "ok": True,
                        "status": 200,
                        "finish": "length",
                        "prompt": 440,
                        "tokens": 18,
                        "ttft_ms": ttft_p50 + 10.0,
                        "tpot_ms": 27.5,
                        "e2e_ms": 650.0,
                        "wait_ms": 30.0 if spec["prefix_defer_ms"] else 0.0,
                        "service_ms": 620.0,
                        "reused_prompt_tokens": 280 if spec["prefix_defer_ms"] else 0,
                        "prefix_defer_v1": child_event,
                        "parent_still_active": True,
                        "output_sha256": f"{trial:02d}00{index:04d}" * 4,
                        "sent_ms": 3300.0 + gap * 100.0,
                        "ended_ms": 3950.0 + gap * 100.0,
                    }
                )
                index += 1
            for gap in range(HOT_CYCLES - 1):
                for i in range(ONESHOT_PER_GAP):
                    requests.append(
                        {
                            "uid": f"t{trial}-oneshot-g{gap}-{i}",
                            "index": index,
                            "trial": trial,
                            "role": "oneshot",
                            "ok": True,
                            "status": 200,
                            "finish": "length",
                            "prompt": 720,
                            "tokens": int(args.max_tokens),
                            "ttft_ms": ttft_p95 + 20.0,
                            "tpot_ms": 30.0,
                            "e2e_ms": 2600.0,
                            "wait_ms": 0.0,
                            "service_ms": 2580.0,
                            "reused_prompt_tokens": 0,
                            "output_sha256": f"{trial:02d}00{index:04d}" * 4,
                            "sent_ms": 4000.0 + index * 20.0,
                            "ended_ms": 6600.0 + index * 20.0,
                        }
                    )
                    index += 1
            if arm == "ABE_density" and trial == 1:
                mismatch = next(
                    (
                        row
                        for row in requests
                        if row.get("role") == "followup"
                    ),
                    None,
                )
                if mismatch is not None:
                    mismatch["output_sha256"] = "f" * 64
            time_scale = 1.0 - 0.04 * base
            for row in requests:
                if finite_number(row.get("sent_ms")):
                    row["sent_ms"] = round(row["sent_ms"] * time_scale, 3)
                if finite_number(row.get("ended_ms")):
                    row["ended_ms"] = round(row["ended_ms"] * time_scale, 3)
            requests.sort(key=lambda row: row["index"])
            wall_ms = max(
                row["ended_ms"] for row in requests
            ) - min(row["sent_ms"] for row in requests)
            defer_counters = {
                key: 0 for key in DEFER_KEYS
            }
            if spec["prefix_defer_ms"]:
                defer_counters.update(
                    {
                        "prefix_deferred": HOT_CYCLES,
                        "prefix_defer_completed": HOT_CYCLES,
                        "prefix_defer_hits": HOT_CYCLES,
                    }
                )
            engine_counters = {
                "prefill_tokens": sum(
                    max(0, row["prompt"] - row["reused_prompt_tokens"])
                    for row in requests
                ),
                "decode_tokens": sum(
                    max(0, row["tokens"] - 1) for row in requests
                ),
                "completed": len(requests),
                "cancelled": 0,
                "rejected": 0,
                "write_overflows": 0,
                "prefix_lookups": 2 * HOT_CYCLES + 6,
                "prefix_hits": 2 * HOT_CYCLES,
                "prefix_evictions": (2 + arm_index) * trial,
                "prefix_fallbacks": 0,
                "reused_prompt_tokens": sum(
                    row["reused_prompt_tokens"] for row in requests
                ),
                "tokens": sum(row["tokens"] for row in requests),
                "steps": 200 + 20 * arm_index,
                "queue_full": 0,
                "queue_expired": 0,
                "queue_predicted": 0,
            }
            if arm == "ABE_density":
                engine_counters["prefix_evictions"] += 1
            metric_block = compute_metrics(
                requests,
                wall_ms,
                defer_counters,
                engine_counters,
                peak,
                float(args.tpot_target_ms),
            )
            if arm == "ABE_density":
                metric_block["background_sse_gap_p95_ms"] = round(
                    bg_gap, 3
                )
            runs.append(
                {
                    "trial": trial,
                    "arm": arm,
                    "arm_config": dict(spec),
                    "wall_ms": round(wall_ms, 3),
                    "request_count": len(requests),
                    "requests": requests,
                    "defer_counters": defer_counters,
                    "engine_counters": engine_counters,
                    "peak_step_tokens": peak,
                    "prefix_defer_active_end": 0,
                    "idle_prefix_tokens_end": 1024,
                    "defer_conservation_ok": True,
                    "metrics": metric_block,
                }
            )
    return runs


def synthetic_generation():
    rows = []
    for session in range(1, HOT_SESSIONS + 1):
        for turn in range(1, SESSION_TURNS + 1):
            rows.append(
                {
                    "session": f"S{session}",
                    "turn": turn,
                    "prompt": 420 + 40 * session + 20 * turn,
                    "output_tokens": SESSION_TURN_MAX_TOKENS,
                    "finish": "length",
                    "ttft_ms": 120.0 + session,
                    "output_sha256": f"gen-{session}-{turn}",
                    "output_chars": 80,
                    "history_sha256": f"hist-{session}-{turn}",
                }
            )
    return {"rows": rows}


def self_test(args):
    out = Path(args.out)
    gpu = {"name": "Synthetic Test GPU", "driver_version": "0"}
    fingerprints = {"tokenflow": "0" * 64, "qwen.gguf": "0" * 64}
    config = build_config(args, gpu=gpu, fingerprints=fingerprints)
    runs = synthetic_runs(args)
    summary = build_summary(config, synthetic_generation(), runs)
    write_outputs(out, summary)
    print(f"self-test wrote {out / 'summary.json'} and {out / 'report.md'}")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("build/ab-combined"),
        help="output directory (default: build/ab-combined)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=2,
        help="number of paired trials with rotated arm order (default: 2)",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=2048,
        help="idle prefix token budget for all arms (default: 2048)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=96,
        help="max_tokens for one-shot long-answer interference requests "
             "(default: 96)",
    )
    parser.add_argument(
        "--tpot-target-ms",
        type=float,
        default=35.0,
        help="TPOT qualification threshold T in ms (default: 35.0)",
    )
    parser.add_argument(
        "--evict-policy",
        choices=EVICT_POLICY_CHOICES,
        default="decay",
        help="prefix eviction policy for the fourth arm "
             "(key ABE_density kept for plot_ab_combined.py compatibility; "
             "default: decay / E3)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if not 64 <= args.prefix_tokens <= 8192:
        parser.error("--prefix-tokens must be in 64..8192")
    if not 1 <= args.max_tokens <= 512:
        parser.error("--max-tokens must be in 1..512")
    if not math.isfinite(args.tpot_target_ms) or args.tpot_target_ms <= 0:
        parser.error("--tpot-target-ms must be a positive finite number")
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
    print(
        f"[ab-combined] generating fixed histories: "
        f"sessions={HOT_SESSIONS} turns={SESSION_TURNS} "
        f"prefix_tokens={args.prefix_tokens} max_tokens={args.max_tokens} "
        f"evict_policy={selected_evict_policy(args)}",
        flush=True,
    )
    session_data, generation_rows = generate_histories(args)
    runs = []
    for trial in range(1, int(args.trials) + 1):
        order = trial_order(trial)
        print(
            f"[ab-combined] trial {trial}/{args.trials} arm order: {order}",
            flush=True,
        )
        for arm in order:
            print(
                f"[ab-combined] trial={trial} arm={arm}",
                flush=True,
            )
            row = execute_run(trial, arm, args, specs, session_data)
            runs.append(row)
            metric_block = row["metrics"]
            print(
                f"[ab-combined] done trial={trial} arm={arm} "
                f"reused={metric_block.get('reused_prompt_tokens_total')} "
                f"prefill={metric_block.get('prefill_tokens_total')} "
                f"bg_p95={fmt(metric_block.get('background_sse_gap_p95_ms'), 1)} "
                f"followup_p95={fmt(metric_block.get('followup_ttft_p95_ms'), 1)} "
                f"tpot_tps={fmt(metric_block.get('tpot_qualified_throughput_tps'), 3)} "
                f"evictions={metric_block.get('prefix_evictions')} "
                f"fail={metric_block.get('failed_requests')}/"
                f"{metric_block.get('requests_total')}",
                flush=True,
            )
    summary = build_summary(
        config,
        {"rows": generation_rows},
        runs,
    )
    write_outputs(out, summary)
    print(
        f"wrote {out / 'summary.json'} and {out / 'report.md'}",
        flush=True,
    )
    return summary


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test(args)
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
