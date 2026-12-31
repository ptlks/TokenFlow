"""Paired real-GPU benchmark for Phase 3 prefix eviction policies.

Policies:
    E0 = lru      (baseline)
    E1 = freq
    E2 = density
    E3 = decay

Feature A (generated answer KV) is enabled for every policy
(TOKENFLOW_PREFIX_GENERATED=1).  A single cache-off server first generates the
fixed histories; every policy/budget/trial then replays exactly the same input
sequence and access order.  Trial order is rotated deterministically among
lru / freq / density / decay.

Three workload segments are covered:
  * hot_short_vs_oneshot_long: 3 short hot sessions repeatedly interleaved,
    with periodic one-shot long-answer interfering sessions.
  * hotspot_shift: hot group A in the first half, hot group B in the second half
    (tests adaptation speed of a bounded window and keeps counterexamples).
  * uniform_round_robin: 4 equally sized sessions in uniform rotation.

Only statistics, lengths, counters, client TTFT and SHA256 digests are exported.
Prompt text and model reply text never enter stdout, summary.json or report.md.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import time

from compare import instance, metrics, PORT
from serving import device


SCHEMA = "tokenflow-prefix-evict-v1"
POLICIES = ("lru", "freq", "density", "decay")
CANDIDATE_POLICIES = tuple(policy for policy in POLICIES if policy != "lru")
POLICY_LABELS = {
    "lru": "E0 (LRU)",
    "freq": "E1 (Freq)",
    "density": "E2 (Density)",
    "decay": "E3 (Decay)",
}
WORKLOADS = (
    "hot_short_vs_oneshot_long",
    "hotspot_shift",
    "uniform_round_robin",
)
WORKLOAD_LABELS = {
    "hot_short_vs_oneshot_long": "Hot Short vs One-Shot Long",
    "hotspot_shift": "Hotspot Shift",
    "uniform_round_robin": "Uniform Round-Robin",
}
WORKLOAD_DESCRIPTIONS = {
    "hot_short_vs_oneshot_long": (
        "3 repeated short hot sessions interleaved, plus periodic one-shot "
        "long-answer interfering sessions"
    ),
    "hotspot_shift": (
        "hot group A for the first 4 rounds, then hot group B for 8 rounds; "
        "bounded-window adaptation and counterexamples are reported honestly"
    ),
    "uniform_round_robin": (
        "4 similar short sessions rotated uniformly; checks for bias or "
        "degradation in an unbiased workload"
    ),
}

CHUNK_TOKENS = 64
HOT_MAX_TOKENS = 16
TURN1_MAX_TOKENS = 16
HOT_ROUNDS = 8
SHIFT_A_ROUNDS = 4
SHIFT_B_ROUNDS = 8
UNIFORM_ROUNDS = 6
LONG_INSERT_ROUNDS = (3, 6)

BENEFIT_GATE_PCT = 5.0
DEGRADATION_TOLERANCE_PCT = 5.0
SEVERE_REUSE_REGRESSION_PCT = 10.0
BENEFIT_METRICS = ("reused_prompt_tokens", "prefill_tokens")
GUARD_METRICS = (
    "reused_prompt_tokens",
    "prefill_tokens",
    "hot_ttft_ms_mean",
    "hot_ttft_ms_p95",
)
METRIC_DIRECTIONS = {
    "reused_prompt_tokens": True,   # higher is better
    "prefill_tokens": False,
    "hot_ttft_ms_mean": False,
    "hot_ttft_ms_p95": False,
    "oneshot_ttft_ms_mean": False,
    "oneshot_ttft_ms_p95": False,
    "uniform_ttft_ms_mean": False,
    "uniform_ttft_ms_p95": False,
    "prefix_evictions": False,
    "prefix_fallbacks": False,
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


def messages_sha256(messages):
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def wait_idle(timeout=30):
    deadline = time.monotonic() + timeout
    state = None
    while time.monotonic() < deadline:
        state = metrics()
        if not any(
            state[key]
            for key in (
                "active",
                "queued",
                "outstanding",
                "positions",
                "reserved",
                "pending_frames",
                "pending_bytes",
                "prefix_defer_active",
            )
        ):
            require(
                state["outstanding"]
                == state["active"]
                == state["reserved"]
                == state["prefix_defer_active"]
                == 0,
                "server did not become idle",
            )
            return state
        time.sleep(0.005)
    raise RuntimeError(f"server did not become idle: {state}")


def chat(messages, max_tokens, cache_key=None):
    """Return (record, text); text stays in memory and is never serialized."""
    body = {"stream": True, "messages": messages, "max_tokens": max_tokens}
    if cache_key is not None:
        body["prompt_cache_key"] = cache_key
    payload = json.dumps(body, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    sent = time.monotonic()
    record = {"ok": False}
    parts = []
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
            content = choice["delta"]["content"]
            if content:
                now = time.monotonic()
                if first is None:
                    first = now
                    record["ttft_ms"] = (first - sent) * 1000
                parts.append(content)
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
    text = "".join(parts)
    record["output_sha256"] = digest.hexdigest()
    record["output_chars"] = len(text)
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
    return dict(
        prompt=prompt,
        reused=reused,
        prefill=prompt - reused,
        tokens=tokens,
        finish=record["finish"],
        ttft_ms=ttft,
        e2e_ms=e2e,
    )


def build_recipes(max_tokens):
    """Build deterministic prompt recipes. Text never leaves this process."""
    recipes = {}

    def add_two_turn(sid, workload, group, filler, a, b):
        user = (
            filler
            + f"\nSession {sid}: What is {a} + {b}? Output only the number."
        )
        recipes[sid] = {
            "workload": workload,
            "role": "hot" if workload != "uniform_round_robin" else "uniform",
            "group": group,
            "kind": "two_turn",
            "turn1": [{"role": "user", "content": user}],
            "followup": "Add 8 to the number above. Output only the number.",
            "max_tokens": HOT_MAX_TOKENS,
        }

    def add_long(sid):
        user = (
            " l" * 720
            + f"\nSession {sid}: List the integers from 1 to 200 in order, "
            "separated by commas. Output only the numbers."
        )
        recipes[sid] = {
            "workload": "hot_short_vs_oneshot_long",
            "role": "oneshot",
            "group": None,
            "kind": "one_turn",
            "turn1": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
        }

    for index in range(1, 4):
        add_two_turn(
            f"H{index}",
            "hot_short_vs_oneshot_long",
            None,
            " h" * 230,
            10 + index,
            20 + index,
        )
    add_long("L1")
    add_long("L2")
    for index in range(1, 4):
        add_two_turn(
            f"A{index}",
            "hotspot_shift",
            "A",
            " a" * 230,
            30 + index,
            40 + index,
        )
        add_two_turn(
            f"B{index}",
            "hotspot_shift",
            "B",
            " b" * 230,
            50 + index,
            60 + index,
        )
    for index in range(1, 5):
        add_two_turn(
            f"U{index}",
            "uniform_round_robin",
            None,
            " u" * 260,
            70 + index,
            80 + index,
        )
    return recipes


def build_request_plan():
    """Return workload -> ordered list of session ids."""
    hot = [f"H{index}" for index in range(1, 4)]
    hot_short = []
    for round_index in range(1, HOT_ROUNDS + 1):
        hot_short.extend(hot)
        if round_index in LONG_INSERT_ROUNDS:
            hot_short.append(f"L{LONG_INSERT_ROUNDS.index(round_index) + 1}")

    group_a = [f"A{index}" for index in range(1, 4)]
    group_b = [f"B{index}" for index in range(1, 4)]
    shift = [
        sid
        for _ in range(SHIFT_A_ROUNDS)
        for sid in group_a
    ] + [
        sid
        for _ in range(SHIFT_B_ROUNDS)
        for sid in group_b
    ]

    uniform_ids = [f"U{index}" for index in range(1, 5)]
    uniform = [
        sid
        for _ in range(UNIFORM_ROUNDS)
        for sid in uniform_ids
    ]
    return {
        "hot_short_vs_oneshot_long": hot_short,
        "hotspot_shift": shift,
        "uniform_round_robin": uniform,
    }


def generate_histories(args):
    """Generate fixed multi-turn histories once on a cache-off server."""
    recipes = build_recipes(args.max_tokens)
    session_data = {}
    generation_rows = []
    with instance(
        "fcfs",
        slots=args.slots,
        engine_slots=max(args.slots, args.prefix_slots, 4),
        prefix_tokens=0,
        prefix_generated=False,
        prefix_evict="lru",
        chunk_tokens=CHUNK_TOKENS,
        request_timing=True,
    ):
        state = wait_idle()
        require(state["slots"] == args.slots, "generation: wrong slot count")
        require(state["prefix_limit"] == 0, "generation: prefix cache is not off")
        require(state["prefix_fallbacks"] == 0, "generation: prefix_fallbacks != 0")
        for sid in sorted(recipes):
            recipe = recipes[sid]
            turn1_messages = recipe["turn1"]
            before = wait_idle()
            record, text = chat(
                turn1_messages,
                TURN1_MAX_TOKENS if recipe["kind"] == "two_turn" else recipe["max_tokens"],
                None,
            )
            parsed = parse_record(record, f"generation/{sid}/turn1", False)
            after = wait_idle()
            require(
                after["prefix_fallbacks"] == 0,
                f"generation/{sid}/turn1: prefix fallback",
            )
            generation_rows.append(
                {
                    "session": sid,
                    "workload": recipe["workload"],
                    "role": recipe["role"],
                    "group": recipe["group"],
                    "turn": 1,
                    "prompt": parsed["prompt"],
                    "output_tokens": parsed["tokens"],
                    "finish": parsed["finish"],
                    "ttft_ms": round(parsed["ttft_ms"], 3),
                    "prefix_fallbacks_total": after["prefix_fallbacks"],
                    "output_sha256": record["output_sha256"],
                }
            )
            if recipe["kind"] == "two_turn":
                replay_messages = [
                    *turn1_messages,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": recipe["followup"]},
                ]
                before = wait_idle()
                record2, _text2 = chat(
                    replay_messages,
                    recipe["max_tokens"],
                    None,
                )
                parsed2 = parse_record(record2, f"generation/{sid}/turn2", False)
                after2 = wait_idle()
                require(
                    after2["prefix_fallbacks"] == 0,
                    f"generation/{sid}/turn2: prefix fallback",
                )
                generation_rows.append(
                    {
                        "session": sid,
                        "workload": recipe["workload"],
                        "role": recipe["role"],
                        "group": recipe["group"],
                        "turn": 2,
                        "prompt": parsed2["prompt"],
                        "output_tokens": parsed2["tokens"],
                        "finish": parsed2["finish"],
                        "ttft_ms": round(parsed2["ttft_ms"], 3),
                        "prefix_fallbacks_total": after2["prefix_fallbacks"],
                        "output_sha256": record2["output_sha256"],
                    }
                )
                reference_sha = record2["output_sha256"]
                replay_max_tokens = recipe["max_tokens"]
            else:
                replay_messages = turn1_messages
                reference_sha = record["output_sha256"]
                replay_max_tokens = recipe["max_tokens"]
            session_data[sid] = {
                "workload": recipe["workload"],
                "role": recipe["role"],
                "group": recipe["group"],
                "messages": replay_messages,
                "history_sha256": messages_sha256(replay_messages),
                "max_tokens": replay_max_tokens,
                "reference_sha": reference_sha,
            }
            print(
                f"generated fixed history: session={sid} "
                f"workload={recipe['workload']} role={recipe['role']} "
                f"replay_prompt="
                f"{parsed2['prompt'] if recipe['kind'] == 'two_turn' else parsed['prompt']} "
                f"max_tokens={replay_max_tokens}",
                flush=True,
            )
        final = wait_idle()
        require(final["prefix_fallbacks"] == 0, "generation: prefix fallback")
    return session_data, generation_rows


def rotated_policy_order(trial):
    base = list(POLICIES)
    offset = trial % len(base)
    return base[offset:] + base[:offset]


def check_server_state(state, *, policy, budget, args, engine_slots):
    require(state["slots"] == args.slots, f"{policy}: wrong slot count")
    require(
        state.get("engine_slots") == engine_slots,
        f"{policy}: wrong engine_slots",
    )
    require(state["prefix_limit"] == budget, f"{policy}: wrong prefix_limit")
    require(
        state["prefix_slots"] == args.prefix_slots,
        f"{policy}: wrong prefix_slots",
    )
    require(
        state.get("prefix_generated") is True,
        f"{policy}: prefix_generated is not enabled",
    )
    require(
        state.get("prefix_evict") == policy,
        f"{policy}: /metrics prefix_evict mismatch: {state.get('prefix_evict')}",
    )


def run_replay(workload, budget, policy, trial, args, session_data, plan):
    engine_slots = max(args.slots, args.prefix_slots, 4)
    rows = []
    label = f"budget={budget} policy={policy} trial={trial + 1} workload={workload}"
    with instance(
        "fcfs",
        slots=args.slots,
        engine_slots=engine_slots,
        prefix_slots=args.prefix_slots,
        prefix_tokens=budget,
        prefix_generated=True,
        prefix_evict=policy,
        chunk_tokens=CHUNK_TOKENS,
        request_timing=True,
    ):
        state = wait_idle()
        check_server_state(
            state,
            policy=policy,
            budget=budget,
            args=args,
            engine_slots=engine_slots,
        )
        for index, sid in enumerate(plan):
            info = session_data[sid]
            cache_key = f"{workload}-{sid}"
            before = wait_idle()
            record, _text = chat(info["messages"], info["max_tokens"], cache_key)
            parsed = parse_record(
                record,
                f"{label} index={index} session={sid}",
                True,
            )
            after = wait_idle()
            require(
                after["idle_prefix_tokens"] <= after["prefix_limit"],
                f"{label}: idle_prefix_tokens exceeds prefix_limit",
            )
            require(
                after.get("prefix_evict") == policy,
                f"{label}: prefix_evict changed during run",
            )
            lookups = after["prefix_lookups"] - before["prefix_lookups"]
            hits = after["prefix_hits"] - before["prefix_hits"]
            evictions = after["prefix_evictions"] - before["prefix_evictions"]
            fallbacks = after["prefix_fallbacks"] - before["prefix_fallbacks"]
            reused_delta = (
                after["reused_prompt_tokens"]
                - before["reused_prompt_tokens"]
            )
            require(lookups == 1, f"{label}: lookup counter did not advance by one")
            require(
                hits == int(parsed["reused"] > 0),
                f"{label}: hit counter mismatch",
            )
            require(
                reused_delta == parsed["reused"],
                f"{label}: metric reused counter mismatch",
            )
            rows.append(
                {
                    "workload": workload,
                    "budget": budget,
                    "policy": policy,
                    "trial": trial,
                    "index": index,
                    "session": sid,
                    "role": info["role"],
                    "group": info["group"],
                    "prompt": parsed["prompt"],
                    "reused_prompt_tokens": parsed["reused"],
                    "prefill_tokens": parsed["prefill"],
                    "ttft_ms": round(parsed["ttft_ms"], 3),
                    "e2e_ms": round(parsed["e2e_ms"], 3),
                    "wait_ms": round(float(record.get("wait_ms", 0.0)), 3),
                    "service_ms": round(float(record.get("service_ms", 0.0)), 3),
                    "output_tokens": parsed["tokens"],
                    "finish": parsed["finish"],
                    "output_sha256": record["output_sha256"],
                    "history_sha256": info["history_sha256"],
                    "prefix_hits_delta": hits,
                    "prefix_lookups_delta": lookups,
                    "prefix_evictions_delta": evictions,
                    "prefix_fallbacks_delta": fallbacks,
                    "prefix_evictions_total": after["prefix_evictions"],
                    "prefix_fallbacks_total": after["prefix_fallbacks"],
                    "idle_prefix_tokens": after["idle_prefix_tokens"],
                    "matches_fixed_a0": (
                        record["output_sha256"] == info["reference_sha"]
                    ),
                    "matches_lru": None,
                }
            )
        final = wait_idle()
        print(
            f"{label}: requests={len(rows)} "
            f"reused={sum(r['reused_prompt_tokens'] for r in rows)} "
            f"prefill={sum(r['prefill_tokens'] for r in rows)} "
            f"evictions={sum(r['prefix_evictions_delta'] for r in rows)} "
            f"fallbacks={final['prefix_fallbacks']}",
            flush=True,
        )
    return rows


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def quantile(values, percent):
    ordered = sorted(float(value) for value in values if finite_number(value))
    if not ordered:
        return None
    index = max(1, math.ceil(len(ordered) * percent / 100.0)) - 1
    return ordered[index]


def mean(values):
    numbers = [float(value) for value in values if finite_number(value)]
    return sum(numbers) / len(numbers) if numbers else None


def rounded(value, digits=3):
    return None if value is None else round(float(value), digits)


def stats_block(rows):
    if not rows:
        return {
            "requests": 0,
            "trials": 0,
            "reused_prompt_tokens": 0,
            "prefill_tokens": 0,
            "hot_ttft_ms_mean": None,
            "hot_ttft_ms_p95": None,
            "oneshot_ttft_ms_mean": None,
            "oneshot_ttft_ms_p95": None,
            "uniform_ttft_ms_mean": None,
            "uniform_ttft_ms_p95": None,
            "ttft_ms_mean": None,
            "ttft_ms_p95": None,
            "prefix_evictions": 0,
            "prefix_fallbacks": 0,
            "sha256_matches_lru": 0,
            "sha256_agreement_with_lru": None,
            "sha256_matches_fixed_a0": 0,
            "sha256_agreement_with_fixed_a0": None,
        }

    def role_metric(role):
        ttft = [
            r["ttft_ms"]
            for r in rows
            if r.get("role") == role and finite_number(r.get("ttft_ms"))
        ]
        return rounded(mean(ttft)), rounded(quantile(ttft, 95))

    all_ttft = [
        r["ttft_ms"]
        for r in rows
        if finite_number(r.get("ttft_ms"))
    ]
    hot_mean, hot_p95 = role_metric("hot")
    oneshot_mean, oneshot_p95 = role_metric("oneshot")
    uniform_mean, uniform_p95 = role_metric("uniform")
    lru_matches = sum(1 for r in rows if r.get("matches_lru") is True)
    a0_matches = sum(1 for r in rows if r.get("matches_fixed_a0") is True)
    return {
        "requests": len(rows),
        "trials": len({r.get("trial") for r in rows}),
        "reused_prompt_tokens": sum(
            int(r.get("reused_prompt_tokens", 0)) for r in rows
        ),
        "prefill_tokens": sum(int(r.get("prefill_tokens", 0)) for r in rows),
        "hot_ttft_ms_mean": hot_mean,
        "hot_ttft_ms_p95": hot_p95,
        "oneshot_ttft_ms_mean": oneshot_mean,
        "oneshot_ttft_ms_p95": oneshot_p95,
        "uniform_ttft_ms_mean": uniform_mean,
        "uniform_ttft_ms_p95": uniform_p95,
        "ttft_ms_mean": rounded(mean(all_ttft)),
        "ttft_ms_p95": rounded(quantile(all_ttft, 95)),
        "prefix_evictions": sum(
            int(r.get("prefix_evictions_delta", 0)) for r in rows
        ),
        "prefix_fallbacks": sum(
            int(r.get("prefix_fallbacks_delta", 0)) for r in rows
        ),
        "sha256_matches_lru": lru_matches,
        "sha256_agreement_with_lru": rounded(lru_matches / len(rows), 6),
        "sha256_matches_fixed_a0": a0_matches,
        "sha256_agreement_with_fixed_a0": rounded(a0_matches / len(rows), 6),
    }


def reduction_pct(baseline, candidate, higher_is_better):
    if baseline is None or candidate is None:
        return None
    base = float(baseline)
    value = float(candidate)
    if abs(base) < 1e-12:
        if abs(value) < 1e-12:
            return 0.0
        if higher_is_better:
            return 100.0 if value > base else -100.0
        return 100.0 if value < base else -100.0
    if higher_is_better:
        return (value - base) / abs(base) * 100.0
    return (base - value) / abs(base) * 100.0


def annotate_comparison(candidate, baseline, *, is_baseline=False):
    deltas = {}
    reductions = {}
    for metric, higher_is_better in METRIC_DIRECTIONS.items():
        base_value = baseline.get(metric)
        cand_value = candidate.get(metric)
        if finite_number(base_value) and finite_number(cand_value):
            deltas[metric] = rounded(cand_value - base_value, 3)
            reductions[metric] = rounded(
                reduction_pct(base_value, cand_value, higher_is_better),
                3,
            )
        else:
            deltas[metric] = None
            reductions[metric] = None
    available = [
        reductions.get(metric)
        for metric in BENEFIT_METRICS
        if reductions.get(metric) is not None
    ]
    benefit_gate_met = (
        any(value >= BENEFIT_GATE_PCT for value in available)
        if not is_baseline
        else False
    )
    degradation_flags = {}
    for metric in GUARD_METRICS:
        value = reductions.get(metric)
        degradation_flags[metric] = (
            not is_baseline
            and value is not None
            and value <= -DEGRADATION_TOLERANCE_PCT
        )
    no_obvious_degradation = not any(degradation_flags.values())
    regressions = []
    if not is_baseline:
        for metric, value in reductions.items():
            if value is not None and value < 0:
                regressions.append(
                    {
                        "metric": metric,
                        "reduction_pct": rounded(value, 3),
                        "baseline": baseline.get(metric),
                        "candidate": candidate.get(metric),
                    }
                )
    return {
        "is_baseline": is_baseline,
        "delta_vs_lru": deltas,
        "reduction_pct_vs_lru": reductions,
        "benefit_gate_metrics_pct": {
            "reused_prompt_tokens": reductions.get("reused_prompt_tokens"),
            "prefill_tokens": reductions.get("prefill_tokens"),
        },
        "benefit_gate_threshold_pct": BENEFIT_GATE_PCT,
        "benefit_gate_met": benefit_gate_met,
        "degradation_flags": degradation_flags,
        "degradation_tolerance_pct": DEGRADATION_TOLERANCE_PCT,
        "no_obvious_degradation": no_obvious_degradation,
        "regressions": regressions,
        "passed_here": benefit_gate_met and no_obvious_degradation,
    }


def summarize_block(rows):
    return stats_block(rows)


def build_budget_tables(samples, budgets, *, workload=None):
    table = {}
    for budget in budgets:
        key = str(budget)
        per_policy = {}
        for policy in POLICIES:
            rows = [
                row
                for row in samples
                if row.get("budget") == budget
                and row.get("policy") == policy
                and (workload is None or row.get("workload") == workload)
            ]
            per_policy[policy] = summarize_block(rows)
        baseline = per_policy["lru"]
        for policy in POLICIES:
            entry = dict(per_policy[policy])
            entry.update(
                annotate_comparison(
                    per_policy[policy],
                    baseline,
                    is_baseline=(policy == "lru"),
                )
            )
            per_policy[policy] = entry
        table[key] = per_policy
    return table


def annotate_matches_lru(samples):
    lru_by_key = {
        (row.get("trial"), row.get("budget"), row.get("workload"), row.get("index")): row.get(
            "output_sha256"
        )
        for row in samples
        if row.get("policy") == "lru"
    }
    for row in samples:
        reference = lru_by_key.get(
            (row.get("trial"), row.get("budget"), row.get("workload"), row.get("index"))
        )
        if reference is not None:
            row["matches_lru"] = row.get("output_sha256") == reference
        elif "matches_lru" not in row:
            row["matches_lru"] = None


def collect_regression_counterexamples(by_budget, workload_tables, budgets):
    counterexamples = []
    for budget in budgets:
        key = str(budget)
        for policy in CANDIDATE_POLICIES:
            block = by_budget[key][policy]
            baseline = by_budget[key]["lru"]
            for metric, reduction in block["reduction_pct_vs_lru"].items():
                if reduction is not None and reduction < 0:
                    counterexamples.append(
                        {
                            "scope": "aggregate",
                            "budget": budget,
                            "policy": policy,
                            "metric": metric,
                            "reduction_pct": reduction,
                            "lru_value": baseline.get(metric),
                            "policy_value": block.get(metric),
                        }
                    )
            for workload in WORKLOADS:
                w_block = workload_tables[workload][key][policy]
                w_baseline = workload_tables[workload][key]["lru"]
                for metric, reduction in w_block["reduction_pct_vs_lru"].items():
                    if reduction is not None and reduction < 0:
                        counterexamples.append(
                            {
                                "scope": workload,
                                "budget": budget,
                                "policy": policy,
                                "metric": metric,
                                "reduction_pct": reduction,
                                "lru_value": w_baseline.get(metric),
                                "policy_value": w_block.get(metric),
                            }
                        )
    return counterexamples


def severe_reuse_regressions(workload_tables, budget, policy):
    severe = []
    key = str(budget)
    for workload in WORKLOADS:
        block = workload_tables[workload][key][policy]
        baseline = workload_tables[workload][key]["lru"]
        reduction = block["reduction_pct_vs_lru"].get("reused_prompt_tokens")
        if (
            reduction is not None
            and reduction < -SEVERE_REUSE_REGRESSION_PCT
        ):
            severe.append(
                {
                    "workload": workload,
                    "metric": "reused_prompt_tokens",
                    "reduction_pct": reduction,
                    "lru_value": baseline.get("reused_prompt_tokens"),
                    "policy_value": block.get("reused_prompt_tokens"),
                }
            )
    return severe


def build_summary(args, gpu, generation_rows, samples, budgets=None):
    budgets = list(budgets if budgets is not None else args.budgets)
    annotate_matches_lru(samples)
    engine_slots = max(args.slots, args.prefix_slots, 4)
    tight_budget = min(budgets)
    loose_budget = max(budgets)
    by_budget = build_budget_tables(samples, budgets)
    workload_tables = {
        workload: build_budget_tables(samples, budgets, workload=workload)
        for workload in WORKLOADS
    }
    workloads = {}
    for workload in WORKLOADS:
        workloads[workload] = {
            "description": WORKLOAD_DESCRIPTIONS[workload],
            "requests_per_trial": sum(
                1
                for row in samples
                if row.get("workload") == workload
                and row.get("policy") == "lru"
                and row.get("trial") == 0
            ),
            "by_budget": workload_tables[workload],
        }
    verdicts = {}
    for policy in CANDIDATE_POLICIES:
        tight = by_budget[str(tight_budget)][policy]
        loose = by_budget[str(loose_budget)][policy]
        tight_reductions = tight["reduction_pct_vs_lru"]
        aggregate_benefit_metrics = {
            metric: tight_reductions.get(metric)
            for metric in BENEFIT_METRICS
        }
        aggregate_benefit_met = any(
            value is not None and value >= BENEFIT_GATE_PCT
            for value in aggregate_benefit_metrics.values()
        )
        severe = severe_reuse_regressions(
            workload_tables,
            tight_budget,
            policy,
        )
        no_severe_reuse_regression = not severe
        tight_benefit_gate_met = bool(
            aggregate_benefit_met and no_severe_reuse_regression
        )
        verdicts[policy] = {
            "label": POLICY_LABELS[policy],
            "tight_budget": tight_budget,
            "loose_budget": loose_budget,
            "tight_benefit_metrics_pct": aggregate_benefit_metrics,
            "tight_benefit_gate_threshold_pct": BENEFIT_GATE_PCT,
            "tight_aggregate_benefit_met": aggregate_benefit_met,
            "tight_severe_reuse_regression_pct": SEVERE_REUSE_REGRESSION_PCT,
            "tight_severe_reuse_regressions": severe,
            "tight_no_severe_reuse_regression": no_severe_reuse_regression,
            "tight_benefit_gate_met": tight_benefit_gate_met,
            "loose_no_obvious_degradation": loose["no_obvious_degradation"],
            "loose_degradation_flags": loose["degradation_flags"],
            "loose_reduction_pct": loose["reduction_pct_vs_lru"],
            "passed": bool(
                tight_benefit_gate_met and loose["no_obvious_degradation"]
            ),
        }
    generation_summary = {
        "requests": len(generation_rows),
        "sessions": len({row.get("session") for row in generation_rows}),
        "prompt_tokens_total": sum(
            int(row.get("prompt", 0)) for row in generation_rows
        ),
        "output_tokens_total": sum(
            int(row.get("output_tokens", 0)) for row in generation_rows
        ),
        "samples": generation_rows,
    }
    config = {
        "schema": SCHEMA,
        "workload": SCHEMA,
        "out": str(args.out),
        "policy": "fcfs",
        "policies": list(POLICIES),
        "policy_labels": POLICY_LABELS,
        "budgets": budgets,
        "tight_budget": tight_budget,
        "loose_budget": loose_budget,
        "trials": args.trials,
        "trial_policy_order": [
            rotated_policy_order(trial) for trial in range(args.trials)
        ],
        "max_tokens": args.max_tokens,
        "hot_max_tokens": HOT_MAX_TOKENS,
        "turn1_max_tokens": TURN1_MAX_TOKENS,
        "slots": args.slots,
        "engine_slots": engine_slots,
        "prefix_slots": args.prefix_slots,
        "chunk_tokens": CHUNK_TOKENS,
        "prefix_generated": True,
        "request_timing": True,
        "workloads": list(WORKLOADS),
        "workload_descriptions": WORKLOAD_DESCRIPTIONS,
        "thresholds": {
            "benefit_gate_pct": BENEFIT_GATE_PCT,
            "degradation_tolerance_pct": DEGRADATION_TOLERANCE_PCT,
            "severe_reuse_regression_pct": SEVERE_REUSE_REGRESSION_PCT,
            "benefit_gate_rule": (
                "tight budget vs E0(lru), all three workload segments combined: "
                "total reused reduction >= 5% OR total prefill reduction >= 5%, "
                "AND no workload segment has reused-token regression > 10%"
            ),
            "loose_guard_rule": (
                "loose budget vs E0(lru): none of reused, prefill, hot mean TTFT "
                "or hot P95 TTFT worsens by 5% or more"
            ),
        },
        "gpu": gpu,
        "fingerprints": {
            "tokenflow": file_sha("build/tokenflow"),
            "qwen.gguf": file_sha(".local/qwen.gguf"),
        },
    }
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "config": config,
        "generation": generation_summary,
        "by_budget": by_budget,
        "workloads": workloads,
        "preregistered": {
            "tight_budget": tight_budget,
            "loose_budget": loose_budget,
            "benefit_gate_pct": BENEFIT_GATE_PCT,
            "degradation_tolerance_pct": DEGRADATION_TOLERANCE_PCT,
            "verdicts": verdicts,
            "regression_counterexamples": collect_regression_counterexamples(
                by_budget,
                workload_tables,
                budgets,
            ),
        },
        "samples": samples,
    }


def fmt(value, spec=".2f"):
    return "n/a" if value is None else format(value, spec)


def fmt_int(value):
    return "n/a" if value is None else f"{int(round(float(value))):,d}"


def fmt_pct(value):
    return "n/a" if value is None else f"{value:+.1f}%"


def gpu_name(gpu):
    if isinstance(gpu, dict):
        name = gpu.get("name")
        return name if isinstance(name, str) and name.strip() else "n/a"
    if isinstance(gpu, str) and gpu.strip():
        return gpu.strip()
    return "n/a"


def render_report(summary):
    config = summary["config"]
    by_budget = summary["by_budget"]
    workloads = summary["workloads"]
    prereg = summary["preregistered"]
    configured_policies = config.get("policies") or list(POLICIES)
    policy_text = ", ".join(
        f"{POLICY_LABELS.get(policy, policy).split()[0]}={policy}"
        for policy in configured_policies
    )
    lines = [
        "# Phase 3 Prefix Eviction Benchmark / 成本感知前缀淘汰对照报告",
        "",
        f"生成时间 / Generated: {summary['generated_at']}",
        "",
        "本报告只包含统计、长度、复用/预填充计数、客户端首字 TTFT、淘汰/回退计数和输出 "
        "SHA256 一致率，不包含任何提示词或模型回复原文。固定历史先由关闭缓存的实例生成，"
        "随后 E0/E1/E2/E3 以完全相同的输入序列与访问顺序回放。"
        " / No prompt or model reply text is exported; fixed histories are "
        "generated once with the cache off, then every policy replays the same "
        "input sequence and access order.",
        "",
        "## 运行配置 / Configuration",
        "",
        "|项 Item|值 Value|",
        "|---|---|",
        f"|schema|{config['schema']}|",
        f"|策略 policies|{policy_text}|",
        f"|预算 budgets|{', '.join(str(budget) for budget in config['budgets'])} "
        f"(tight={config['tight_budget']}, loose={config['loose_budget']})|",
        f"|trial 数 / trials|{config['trials']} "
        f"(policy order: {config['trial_policy_order']})|",
        f"|slots / engine_slots / prefix_slots|{config['slots']} / "
        f"{config['engine_slots']} / {config['prefix_slots']}|",
        f"|chunk_tokens / prefix_alignment|{config['chunk_tokens']} / "
        f"{config['chunk_tokens']}|",
        f"|prefix_generated（特性 A）|{config['prefix_generated']}|",
        f"|max_tokens（一次性长回答）|{config['max_tokens']}|",
        f"|hot / follow-up max_tokens|{config['hot_max_tokens']}|",
        f"|GPU|{gpu_name(config.get('gpu'))}|",
        "",
        "## 预注册门槛 / Pre-registered gates",
        "",
        f"- 紧预算 / tight budget = `{prereg['tight_budget']}`，宽松预算 / loose budget = "
        f"`{prereg['loose_budget']}`。",
        f"- 收益门槛 / benefit gate: 相对 `E0 (LRU)`，紧预算下全部三个负载段合并后的"
        f"总复用增幅 >= {prereg['benefit_gate_pct']:.0f}% 或总预填充降幅 >= "
        f"{prereg['benefit_gate_pct']:.0f}%，且任一负载段不得出现超过 "
        f"{prereg.get('severe_reuse_regression_pct', SEVERE_REUSE_REGRESSION_PCT):.0f}% "
        "的严重复用退化（防止 `hotspot_shift` 锁死）。"
        " / Tight-budget aggregate gain across all three workload segments "
        ">= 5% in total reused tokens OR >= 5% reduction in total prefill tokens, AND no workload "
        "segment has a reused-token regression worse than 10%.",
        f"- 宽松预算守门 / loose guard: 总复用、总预填充、热点 TTFT 均值或 P95 任一项"
        f"相对 `E0 (LRU)` 退化 >= {prereg['degradation_tolerance_pct']:.0f}% 即视为明显退化。"
        " / No obvious degradation (>=5% worsening) at the loose budget.",
        "- 所有负向增量（退化反例）均原样保留在 `summary.json` 与下方列表中。"
        " / All negative deltas are retained as honest counterexamples.",
        "",
        "## 1. 跨负载汇总 / Aggregate by budget and policy",
        "",
        "|预算 Budget|策略 Policy|请求 n|复用 reused|预填充 prefill|热点 TTFT 均值|"
        "热点 TTFT P95|一次性长回答均值|一次性长回答 P95|均匀轮询均值|均匀轮询 P95|"
        "淘汰 evictions|回退 fallbacks|SHA256 与 LRU 一致率|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in config["budgets"]:
        key = str(budget)
        for policy in POLICIES:
            block = by_budget[key][policy]
            lines.append(
                f"|{budget}|{POLICY_LABELS[policy]}|{block['requests']}|"
                f"{fmt_int(block['reused_prompt_tokens'])}|"
                f"{fmt_int(block['prefill_tokens'])}|"
                f"{fmt(block['hot_ttft_ms_mean'])}|"
                f"{fmt(block['hot_ttft_ms_p95'])}|"
                f"{fmt(block['oneshot_ttft_ms_mean'])}|"
                f"{fmt(block['oneshot_ttft_ms_p95'])}|"
                f"{fmt(block['uniform_ttft_ms_mean'])}|"
                f"{fmt(block['uniform_ttft_ms_p95'])}|"
                f"{block['prefix_evictions']}|{block['prefix_fallbacks']}|"
                f"{fmt(100 * block['sha256_agreement_with_lru'], '.1f') if block['sha256_agreement_with_lru'] is not None else 'n/a'}%|"
            )
    lines.extend(
        [
            "",
            "## 2. 相对 LRU 的增量与门槛判定 / Deltas vs LRU and gate verdicts",
            "",
            "|预算 Budget|策略 Policy|Δreused|Δprefill|Δhot mean|Δhot P95|"
            "Δoneshot mean|Δoneshot P95|Δevictions|复用降幅%|预填充降幅%|"
            "热点P95降幅%|收益门槛|无明显退化|本预算判定|",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for budget in config["budgets"]:
        key = str(budget)
        for policy in POLICIES:
            block = by_budget[key][policy]
            delta = block["delta_vs_lru"]
            red = block["reduction_pct_vs_lru"]
            lines.append(
                f"|{budget}|{POLICY_LABELS[policy]}|"
                f"{fmt(delta.get('reused_prompt_tokens'))}|"
                f"{fmt(delta.get('prefill_tokens'))}|"
                f"{fmt(delta.get('hot_ttft_ms_mean'))}|"
                f"{fmt(delta.get('hot_ttft_ms_p95'))}|"
                f"{fmt(delta.get('oneshot_ttft_ms_mean'))}|"
                f"{fmt(delta.get('oneshot_ttft_ms_p95'))}|"
                f"{fmt(delta.get('prefix_evictions'))}|"
                f"{fmt(red.get('reused_prompt_tokens'))}|"
                f"{fmt(red.get('prefill_tokens'))}|"
                f"{fmt(red.get('hot_ttft_ms_p95'))}|"
                f"{block['benefit_gate_met']}|"
                f"{block['no_obvious_degradation']}|"
                f"{block['passed_here']}|"
            )
    lines.extend(
        [
            "",
            "说明：Δ = 候选 − E0(LRU)；降幅% = 相对 E0 的改善百分比，负值表示退化。"
            " / Delta = candidate - LRU; reduction% is improvement vs LRU, "
            "negative means regression.",
            "",
            "## 3. 分负载段结果 / Per-workload segment results",
            "",
        ]
    )
    for workload in WORKLOADS:
        lines.extend(
            [
                f"### {workload} — {WORKLOAD_LABELS[workload]}",
                "",
                f"{workloads[workload]['description']} "
                f"(requests/trial={workloads[workload]['requests_per_trial']})",
                "",
                "|预算 Budget|策略 Policy|复用 reused|预填充 prefill|热点均值|热点P95|"
                "一次性均值|一次性P95|均匀均值|均匀P95|淘汰 evictions|回退 fallbacks|"
                "SHA256=Lru|Δreused|Δprefill|ΔhotP95|退化项 regressions|",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for budget in config["budgets"]:
            key = str(budget)
            for policy in POLICIES:
                block = workloads[workload]["by_budget"][key][policy]
                delta = block["delta_vs_lru"]
                regressions = ", ".join(
                    f"{item['metric']} {fmt_pct(item['reduction_pct'])}"
                    for item in block["regressions"]
                ) or "—"
                lines.append(
                    f"|{budget}|{POLICY_LABELS[policy]}|"
                    f"{fmt_int(block['reused_prompt_tokens'])}|"
                    f"{fmt_int(block['prefill_tokens'])}|"
                    f"{fmt(block['hot_ttft_ms_mean'])}|"
                    f"{fmt(block['hot_ttft_ms_p95'])}|"
                    f"{fmt(block['oneshot_ttft_ms_mean'])}|"
                    f"{fmt(block['oneshot_ttft_ms_p95'])}|"
                    f"{fmt(block['uniform_ttft_ms_mean'])}|"
                    f"{fmt(block['uniform_ttft_ms_p95'])}|"
                    f"{block['prefix_evictions']}|{block['prefix_fallbacks']}|"
                    f"{fmt(100 * block['sha256_agreement_with_lru'], '.1f') if block['sha256_agreement_with_lru'] is not None else 'n/a'}%|"
                    f"{fmt(delta.get('reused_prompt_tokens'))}|"
                    f"{fmt(delta.get('prefill_tokens'))}|"
                    f"{fmt(delta.get('hot_ttft_ms_p95'))}|"
                    f"{regressions}|"
                )
        lines.append("")
    lines.extend(
        [
            "## 4. 预注册结论 / Pre-registered verdicts",
            "",
            "|策略 Policy|紧预算|合并复用降幅%|合并预填充降幅%|总收益>=5%|"
            "严重复用退化(>10%)|无严重复用退化|紧预算门槛|宽松预算|"
            "宽松预算无明显退化|宽松预算退化标记|预注册通过|",
            "|---|---:|---:|---:|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for policy in CANDIDATE_POLICIES:
        verdict = prereg["verdicts"][policy]
        metrics = verdict["tight_benefit_metrics_pct"]
        severe = verdict.get("tight_severe_reuse_regressions") or []
        severe_text = ", ".join(
            f"{item.get('workload', 'n/a')}="
            f"{fmt_pct(item.get('reduction_pct'))}"
            for item in severe
        ) or "none"
        flags = ", ".join(
            f"{metric}={value}"
            for metric, value in verdict["loose_degradation_flags"].items()
            if value
        ) or "none"
        lines.append(
            f"|{POLICY_LABELS[policy]}|{verdict['tight_budget']}|"
            f"{fmt_pct(metrics.get('reused_prompt_tokens'))}|"
            f"{fmt_pct(metrics.get('prefill_tokens'))}|"
            f"{verdict.get('tight_aggregate_benefit_met')}|"
            f"{severe_text}|"
            f"{verdict.get('tight_no_severe_reuse_regression')}|"
            f"{verdict['tight_benefit_gate_met']}|"
            f"{verdict['loose_budget']}|"
            f"{verdict['loose_no_obvious_degradation']}|{flags}|"
            f"{verdict['passed']}|"
        )
    counterexamples = prereg["regression_counterexamples"]
    lines.extend(
        [
            "",
            "## 5. 退化反例清单 / Regression counterexamples (honest retention)",
            "",
        ]
    )
    if not counterexamples:
        lines.append("- 本范围内未观察到相对 E0 (LRU) 的负向增量。"
                     " / No negative delta vs LRU was observed in this run.")
    else:
        lines.extend(
            [
                "|范围 Scope|预算 Budget|策略 Policy|指标 Metric|降幅% Reduction|"
                "LRU 值|候选值|",
                "|---|---:|---|---|---:|---:|---:|",
            ]
        )
        for item in counterexamples:
            lines.append(
                f"|{item['scope']}|{item['budget']}|{item['policy']}|"
                f"{item['metric']}|{fmt(item['reduction_pct'])}|"
                f"{fmt(item['lru_value'])}|{fmt(item['policy_value'])}|"
            )
    generation = summary.get("generation", {})
    lines.extend(
        [
            "",
            "## 6. 校验与复现 / Validation and reproduction",
            "",
            f"- 固定历史生成 / Fixed-history generation: "
            f"{generation.get('sessions', 'n/a')} sessions, "
            f"{generation.get('requests', 'n/a')} requests, prompt tokens="
            f"{generation.get('prompt_tokens_total', 'n/a')}, output tokens="
            f"{generation.get('output_tokens_total', 'n/a')}。",
            "- 每条回放请求校验 `ok==True`、`status==200`、`prefix_generated=true`、"
            "`reused_prompt_tokens < prompt`、`prefill_tokens == prompt - reused_prompt_tokens`、"
            "lookup/hit/reused 计数增量一致，且 `idle_prefix_tokens <= prefix_limit`。"
            " / Per-request protocol and counter invariants are checked.",
            "- `sha256_agreement_with_lru` 是每条请求输出文本 SHA256 与同一 trial 的 "
            "`E0 (LRU)` 对应请求完全一致的比例；贪心解码在缓存复用与重新预填充之间"
            "可能存在浮点归约差异，因此如实记录而不强行要求 100%。"
            " / SHA256 agreement compares each request's output digest with the "
            "same-trial LRU request; greedy floating-point differences are "
            "reported honestly.",
            "- 复算 / reproduce:",
            "",
            "~~~bash",
            f"python3 tools/prefix_evict_bench.py --out {config['out']} "
            f"--budgets {','.join(str(b) for b in config['budgets'])} "
            f"--trials {config['trials']} --max-tokens {config['max_tokens']} "
            f"--slots {config['slots']} --prefix-slots {config['prefix_slots']}",
            "~~~",
            "",
        ]
    )
    return "\n".join(lines)


def run(args):
    budgets = sorted(args.budgets)
    args.budgets = budgets
    args.out.mkdir(parents=True, exist_ok=True)
    gpu = device()
    print(
        f"generating fixed histories (max_tokens={args.max_tokens}, "
        f"slots={args.slots}, prefix_slots={args.prefix_slots})",
        flush=True,
    )
    session_data, generation_rows = generate_histories(args)
    plans = build_request_plan()
    samples = []
    for trial in range(args.trials):
        order = rotated_policy_order(trial)
        print(f"trial {trial + 1}/{args.trials} policy order: {order}", flush=True)
        for budget in budgets:
            for policy in order:
                for workload in WORKLOADS:
                    samples.extend(
                        run_replay(
                            workload,
                            budget,
                            policy,
                            trial,
                            args,
                            session_data,
                            plans[workload],
                        )
                    )
    summary = build_summary(
        args,
        gpu,
        generation_rows,
        samples,
        budgets=budgets,
    )
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    (args.out / "report.md").write_text(
        render_report(summary),
        encoding="utf8",
        newline="\n",
    )
    print(f"wrote {args.out / 'summary.json'} and {args.out / 'report.md'}", flush=True)
    verdicts = summary["preregistered"]["verdicts"]
    print(
        "pre-registered verdicts:",
        {policy: verdicts[policy]["passed"] for policy in verdicts},
        flush=True,
    )
    print(
        "regression counterexamples:",
        len(summary["preregistered"]["regression_counterexamples"]),
        flush=True,
    )


def parse_budgets(text):
    try:
        values = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid budgets: {text}") from error
    if not values:
        raise argparse.ArgumentTypeError("budgets must not be empty")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("budgets must not contain duplicates")
    for value in values:
        if not 64 <= value <= 8192:
            raise argparse.ArgumentTypeError(
                f"budget {value} outside 64..8192"
            )
    return values


def parse_args(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--out",
        type=Path,
        default=Path("build/prefix-evict"),
        help="output directory (default: build/prefix-evict)",
    )
    cli.add_argument(
        "--budgets",
        type=parse_budgets,
        default=parse_budgets("1024,4096"),
        help="comma-separated prefix token budgets (default: 1024,4096)",
    )
    cli.add_argument(
        "--trials",
        type=int,
        default=2,
        help="paired trials with rotated policy order (default: 2)",
    )
    cli.add_argument(
        "--max-tokens",
        type=int,
        default=160,
        help="max output tokens for one-shot long-answer sessions (default: 160)",
    )
    cli.add_argument(
        "--slots",
        type=int,
        default=2,
        help="server execution slots (default: 2)",
    )
    cli.add_argument(
        "--prefix-slots",
        type=int,
        default=6,
        help="prefix pool sequence slots (default: 6)",
    )
    args = cli.parse_args(argv)
    if args.trials < 1:
        cli.error("--trials must be positive")
    if not 1 <= args.slots <= 8:
        cli.error("--slots must be in 1..8")
    if not args.slots <= args.prefix_slots <= 8:
        cli.error("--prefix-slots must be in slots..8")
    if not 1 <= args.max_tokens <= 512:
        cli.error("--max-tokens must be in 1..512")
    return args


if __name__ == "__main__":
    run(parse_args())
