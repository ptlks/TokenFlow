"""Draw the Feature B 2x2 factorial (prefix_defer_v2 x step_tokens) summary.

Usage:
    python tools/plot_step_defer.py <summary.json or directory> [--out-dir <dir>]

If a directory is passed, <dir>/summary.json is read. Outputs:
    <out-dir>/step_defer.png   (300 DPI)
    <out-dir>/step_defer.pdf   (vector)

--out-dir defaults to the directory containing summary.json. All plot labels
are English so the figure renders identically on Linux and Windows without a
CJK font.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#142f3b"
DIM = "#48616d"
GRID = "#dce5e6"
BG = "#f7f9f9"

ARMS = ("B0", "B1", "B2", "B3")
BLUE = "#2d5baf"
TEAL = "#08796a"
AMBER = "#c9861a"
RED = "#ad4937"
SLATE = "#6f8490"
LOSS = "#ad4937"

INTERACTION_METRICS = (
    ("background_sse_gap_p95_ms", "BG SSE P95"),
    ("background_sse_gap_p99_ms", "BG SSE P99"),
    ("followup_ttft_p50_ms", "Follow-up TTFT P50"),
    ("followup_ttft_p95_ms", "Follow-up TTFT P95"),
)


def as_dict(value):
    return value if isinstance(value, dict) else {}


def as_list(value):
    return value if isinstance(value, list) else []


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def to_float(value):
    return float(value) if finite_number(value) else None


def style(font=None):
    family = font or "DejaVu Sans"
    mpl.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans", "sans-serif"],
            "axes.unicode_minus": False,
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": DIM,
            "xtick.color": DIM,
            "ytick.color": DIM,
            "axes.edgecolor": GRID,
            "figure.facecolor": BG,
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def base(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.tick_params(axis="both", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def base_twin(ax):
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.tick_params(axis="y", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.patch.set_visible(False)


def export(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return png, pdf


def resolve_source(source):
    path = Path(source)
    if path.is_dir():
        path = path / "summary.json"
    if not path.exists():
        raise SystemExit(f"summary.json not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read {path}: {error}")
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a JSON object")
    return path, data


def load_summary(source):
    path, data = resolve_source(source)
    strata = data.get("strata")
    if not isinstance(strata, dict) or not strata:
        raise SystemExit(
            f"{path}: not a step_defer_bench summary.json "
            "(missing strata section)"
        )
    return path, data


def fmt_ms(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_tps(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_compact(value):
    if value is None:
        return "n/a"
    if abs(value) >= 10000:
        return f"{value / 1000.0:.1f}k"
    return f"{value:,.0f}"


def fmt_rate(value):
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def fmt_signed(value, digits=2, suffix=""):
    if value is None:
        return "n/a"
    if abs(value) < 0.5 * (10 ** -digits):
        return f"{0:.{digits}f}{suffix}"
    return f"{value:+.{digits}f}{suffix}"


def fmt_counts(values):
    return "/".join("n/a" if value is None else f"{value:,.0f}" for value in values)


def fmt_rates(values):
    return "/".join(fmt_rate(value) for value in values)


def gpu_name(value):
    if isinstance(value, dict):
        name = value.get("name")
        return name.strip() if isinstance(name, str) and name.strip() else "n/a"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "n/a"


def is_adverse(value, baseline, direction):
    if value is None or baseline is None:
        return False
    delta = value - baseline
    tolerance = 1e-9
    if direction == "higher_is_better":
        return delta < -tolerance
    if direction == "lower_is_better":
        return delta > tolerance
    return False


def adverse_flags(values, direction):
    baseline = values.get("B0")
    return {
        arm: is_adverse(values.get(arm), baseline, direction)
        for arm in ARMS
    }


def stratum_metric_map(stratum):
    by_arm = as_dict(as_dict(stratum).get("by_arm"))
    return {arm: as_dict(by_arm.get(arm)) for arm in ARMS}


def paired_metric(stratum, metric):
    stratum = as_dict(stratum)
    paired = as_dict(stratum.get("aggregate_paired"))
    entry = as_dict(paired.get(metric))
    values = as_dict(entry.get("values"))
    metric_map = stratum_metric_map(stratum)
    resolved_values = {}
    for arm in ARMS:
        value = to_float(values.get(arm))
        if value is None:
            value = to_float(metric_map[arm].get(metric))
        resolved_values[arm] = value

    def diff(left, right):
        a = resolved_values.get(left)
        b = resolved_values.get(right)
        if a is None or b is None:
            return None
        return a - b

    b1_b0 = to_float(entry.get("B1_minus_B0"))
    if b1_b0 is None:
        b1_b0 = diff("B1", "B0")
    b3_b2 = to_float(entry.get("B3_minus_B2"))
    if b3_b2 is None:
        b3_b2 = diff("B3", "B2")
    b3_b0 = to_float(entry.get("B3_minus_B0"))
    if b3_b0 is None:
        b3_b0 = diff("B3", "B0")
    interaction = to_float(entry.get("interaction"))
    if interaction is None and b3_b2 is not None and b1_b0 is not None:
        interaction = b3_b2 - b1_b0
    return {
        "values": resolved_values,
        "B1_minus_B0": b1_b0,
        "B3_minus_B2": b3_b2,
        "B3_minus_B0": b3_b0,
        "interaction": interaction,
    }


def collect_step_data(data):
    config = as_dict(data.get("config"))
    strata = as_dict(data.get("strata"))
    mixed = as_dict(strata.get("mixed_overlap"))
    no_prefix = as_dict(strata.get("no_prefix_counterexample"))
    if not mixed and not no_prefix:
        raise SystemExit(
            "summary.json contains neither mixed_overlap nor "
            "no_prefix_counterexample strata"
        )
    mixed_map = stratum_metric_map(mixed)
    no_prefix_map = stratum_metric_map(no_prefix)

    mixed_gap_p95 = {
        arm: to_float(mixed_map[arm].get("background_sse_gap_p95_ms"))
        for arm in ARMS
    }
    mixed_gap_p99 = {
        arm: to_float(mixed_map[arm].get("background_sse_gap_p99_ms"))
        for arm in ARMS
    }
    mixed_ttft_p50 = {
        arm: to_float(mixed_map[arm].get("followup_ttft_p50_ms"))
        for arm in ARMS
    }
    mixed_ttft_p95 = {
        arm: to_float(mixed_map[arm].get("followup_ttft_p95_ms"))
        for arm in ARMS
    }
    mixed_throughput = {
        arm: to_float(mixed_map[arm].get("tpot_qualified_throughput_tps"))
        for arm in ARMS
    }
    mixed_total_throughput = {
        arm: to_float(mixed_map[arm].get("total_output_throughput_tps"))
        for arm in ARMS
    }
    mixed_reuse = {
        arm: to_float(mixed_map[arm].get("reused_prompt_tokens_total"))
        for arm in ARMS
    }

    no_prefix_ttft_p50 = {
        arm: to_float(no_prefix_map[arm].get("all_client_ttft_p50_ms"))
        for arm in ARMS
    }
    no_prefix_ttft_p95 = {
        arm: to_float(no_prefix_map[arm].get("all_client_ttft_p95_ms"))
        for arm in ARMS
    }
    no_prefix_throughput = {
        arm: to_float(no_prefix_map[arm].get("tpot_qualified_throughput_tps"))
        for arm in ARMS
    }
    no_prefix_total_throughput = {
        arm: to_float(no_prefix_map[arm].get("total_output_throughput_tps"))
        for arm in ARMS
    }
    no_prefix_reuse = {
        arm: to_float(no_prefix_map[arm].get("reused_prompt_tokens_total"))
        for arm in ARMS
    }
    no_prefix_parent_hit = {
        arm: to_float(no_prefix_map[arm].get("parent_hit_rate"))
        for arm in ARMS
    }
    no_prefix_wait = {
        arm: to_float(no_prefix_map[arm].get("wait_fallthrough_total"))
        for arm in ARMS
    }
    no_prefix_evictions = {
        arm: to_float(no_prefix_map[arm].get("prefix_evictions"))
        for arm in ARMS
    }

    interactions = []
    for metric, label in INTERACTION_METRICS:
        pair = paired_metric(mixed, metric)
        interactions.append((label, pair["interaction"]))

    entries = [
        entry
        for entry in as_list(as_dict(data.get("counterexamples")).get("entries"))
        if isinstance(entry, dict)
    ]
    type_counts = Counter(str(entry.get("type")) for entry in entries)
    no_prefix_regressions = sum(
        1
        for entry in entries
        if entry.get("stratum") == "no_prefix_counterexample"
        and entry.get("type") in ("metric_regression", "interaction_regression")
    )

    result = {
        "config": config,
        "generated_at": data.get("generated_at"),
        "mixed": {
            "gap_p95": mixed_gap_p95,
            "gap_p99": mixed_gap_p99,
            "gap_p95_adverse": adverse_flags(
                mixed_gap_p95, "lower_is_better"
            ),
            "gap_p99_adverse": adverse_flags(
                mixed_gap_p99, "lower_is_better"
            ),
            "ttft_p50": mixed_ttft_p50,
            "ttft_p95": mixed_ttft_p95,
            "ttft_p50_adverse": adverse_flags(
                mixed_ttft_p50, "lower_is_better"
            ),
            "ttft_p95_adverse": adverse_flags(
                mixed_ttft_p95, "lower_is_better"
            ),
            "throughput": mixed_throughput,
            "throughput_adverse": adverse_flags(
                mixed_throughput, "higher_is_better"
            ),
            "total_throughput": mixed_total_throughput,
            "reuse": mixed_reuse,
            "reuse_adverse": adverse_flags(
                mixed_reuse, "higher_is_better"
            ),
        },
        "interactions": interactions,
        "no_prefix": {
            "ttft_p50": no_prefix_ttft_p50,
            "ttft_p95": no_prefix_ttft_p95,
            "ttft_p50_adverse": adverse_flags(
                no_prefix_ttft_p50, "lower_is_better"
            ),
            "ttft_p95_adverse": adverse_flags(
                no_prefix_ttft_p95, "lower_is_better"
            ),
            "throughput": no_prefix_throughput,
            "throughput_adverse": adverse_flags(
                no_prefix_throughput, "higher_is_better"
            ),
            "total_throughput": no_prefix_total_throughput,
            "reuse": no_prefix_reuse,
            "parent_hit": no_prefix_parent_hit,
            "wait": no_prefix_wait,
            "evictions": no_prefix_evictions,
        },
        "counterexamples": {
            "total": len(entries),
            "metric_regression": type_counts.get("metric_regression", 0),
            "interaction_regression": type_counts.get(
                "interaction_regression", 0
            ),
            "wait_fallthrough": type_counts.get("wait_fallthrough", 0),
            "request_failure": type_counts.get("request_failure", 0),
            "no_prefix_regressions": no_prefix_regressions,
        },
    }

    values = []
    for group in (
        mixed_gap_p95,
        mixed_gap_p99,
        mixed_ttft_p50,
        mixed_ttft_p95,
        mixed_throughput,
        mixed_total_throughput,
        mixed_reuse,
        no_prefix_ttft_p50,
        no_prefix_ttft_p95,
        no_prefix_throughput,
        no_prefix_total_throughput,
        no_prefix_reuse,
    ):
        values.extend(value for value in group.values() if value is not None)
    if not values:
        raise SystemExit("summary.json contains no plottable numeric values")
    return result


def draw_pair_bars(
    ax,
    x_values,
    first_values,
    second_values,
    first_color,
    second_color,
    first_formatter,
    second_formatter,
    first_adverse,
    second_adverse,
    *,
    width=0.33,
    stride=0.36,
    label_size=8.0,
):
    max_value = 0.0
    for index, arm in enumerate(ARMS):
        for offset, values, color, formatter, adverse in (
            (-stride / 2.0, first_values, first_color, first_formatter,
             first_adverse),
            (stride / 2.0, second_values, second_color, second_formatter,
             second_adverse),
        ):
            value = values.get(arm)
            height = max(0.0, value) if value is not None else 0.0
            if value is not None and value > max_value:
                max_value = value
            flag = bool(adverse.get(arm))
            bars = ax.bar(
                [x_values[index] + offset],
                [height],
                width=width,
                color=color,
                zorder=3,
                edgecolor=LOSS if flag else "white",
                linewidth=1.4 if flag else 0.5,
            )
            ax.bar_label(
                bars,
                labels=[formatter(value) if value is not None else "n/a"],
                padding=3,
                fontsize=label_size,
                color=INK,
                weight="bold",
            )
    return max_value


def arm_tick_labels(config):
    step = config.get("step_tokens", 64)
    if step is None:
        step = 64
    return [
        "B0\nBase",
        "B1\n+V2 Defer",
        f"B2\n+Step {step}",
        f"B3\n+V2 +Step {step}",
    ]


def draw_step(plot_data, out_dir):
    config = plot_data["config"]
    trials = config.get("trials", "n/a")
    slots = config.get("slots", "n/a")
    defer_ms = config.get("defer_ms", "n/a")
    step_tokens = config.get("step_tokens", "n/a")
    tpot_target = to_float(config.get("tpot_target_ms"))
    tpot_text = "n/a" if tpot_target is None else f"{tpot_target:.1f}"
    gpu = gpu_name(config.get("gpu"))
    generated = plot_data.get("generated_at") or "n/a"
    tick_labels = arm_tick_labels(config)
    xs = list(range(len(ARMS)))

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6))
    (ax_a1, ax_a2), (ax_b1, ax_b2) = axes
    fig.subplots_adjust(
        top=0.785,
        bottom=0.155,
        left=0.065,
        right=0.905,
        wspace=0.27,
        hspace=0.44,
    )
    fig.text(
        0.045,
        0.955,
        "TokenFlow    /    STEP DEFER 2x2 FACTORIAL",
        color=BLUE,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.045,
        0.902,
        (
            "Feature B: Prefix Defer v2 x Step Tokens - "
            "Latency, Throughput & Honest Counterexample"
        ),
        fontsize=19.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.855,
        (
            "mixed_overlap + no_prefix_counterexample  |  "
            f"{trials} trials x 2 strata x 4 arms  |  "
            f"slots={slots}, defer_ms={defer_ms}, step_tokens={step_tokens}, "
            f"TPOT target={tpot_text} ms  |  GPU: {gpu}"
        ),
        color=DIM,
        fontsize=10.2,
    )

    mixed = plot_data["mixed"]

    # Panel A1: background decode SSE text gap P95/P99.
    base(ax_a1)
    gap_max = draw_pair_bars(
        ax_a1,
        xs,
        mixed["gap_p95"],
        mixed["gap_p99"],
        BLUE,
        RED,
        fmt_ms,
        fmt_ms,
        mixed["gap_p95_adverse"],
        mixed["gap_p99_adverse"],
    )
    ax_a1.set_xlim(-0.55, 3.55)
    ax_a1.set_ylim(0, gap_max * 1.30 if gap_max > 0 else 1.0)
    ax_a1.set_xticks(xs)
    ax_a1.set_xticklabels(tick_labels, fontsize=8.4)
    ax_a1.set_ylabel("Background SSE text gap (ms)", fontsize=9.4)
    ax_a1.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a1.set_title(
        "Panel A1: Background SSE Text Gap P95 / P99 (mixed_overlap)",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax_a1.legend(
        handles=[
            Patch(facecolor=BLUE, label="SSE gap P95"),
            Patch(facecolor=RED, label="SSE gap P99"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=8.4,
        handlelength=0.95,
        columnspacing=1.0,
    )

    # Panel A2: follow-up client TTFT P50/P95 and interaction box.
    base(ax_a2)
    ttft_max = draw_pair_bars(
        ax_a2,
        xs,
        mixed["ttft_p50"],
        mixed["ttft_p95"],
        TEAL,
        RED,
        fmt_ms,
        fmt_ms,
        mixed["ttft_p50_adverse"],
        mixed["ttft_p95_adverse"],
    )
    ax_a2.set_xlim(-0.55, 3.55)
    ax_a2.set_ylim(0, ttft_max * 1.60 if ttft_max > 0 else 1.0)
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(tick_labels, fontsize=8.4)
    ax_a2.set_ylabel("Follow-up client TTFT (ms)", fontsize=9.4)
    ax_a2.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a2.set_title(
        "Panel A2: Follow-up Client TTFT P50 / P95 (mixed_overlap)",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax_a2.legend(
        handles=[
            Patch(facecolor=TEAL, label="TTFT P50"),
            Patch(facecolor=RED, label="TTFT P95"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=8.4,
        handlelength=0.95,
        columnspacing=1.0,
    )
    interaction_lines = ["Interaction = (B3 - B2) - (B1 - B0)"]
    for label, value in plot_data["interactions"]:
        interaction_lines.append(
            f"{label}: {fmt_signed(value, 2, ' ms')}"
        )
    ax_a2.text(
        0.015,
        0.975,
        "\n".join(interaction_lines),
        transform=ax_a2.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        color=INK,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="white",
            edgecolor="#cfdadc",
            linewidth=0.8,
            alpha=0.96,
        ),
    )

    # Panel B1: TPOT-qualified throughput and reused tokens (mixed_overlap).
    base(ax_b1)
    ax_b1r = ax_b1.twinx()
    base_twin(ax_b1r)
    throughput_max = 0.0
    reuse_max = 0.0
    for index, arm in enumerate(ARMS):
        value = mixed["throughput"].get(arm)
        height = max(0.0, value) if value is not None else 0.0
        if value is not None and value > throughput_max:
            throughput_max = value
        adverse = bool(mixed["throughput_adverse"].get(arm))
        bar = ax_b1.bar(
            [index - 0.17],
            [height],
            width=0.30,
            color=TEAL,
            zorder=3,
            edgecolor=LOSS if adverse else "white",
            linewidth=1.4 if adverse else 0.5,
        )
        ax_b1.bar_label(
            bar,
            labels=[fmt_tps(value) if value is not None else "n/a"],
            padding=3,
            fontsize=7.8,
            color=INK,
            weight="bold",
        )
        reuse_value = mixed["reuse"].get(arm)
        reuse_height = (
            max(0.0, reuse_value) if reuse_value is not None else 0.0
        )
        if reuse_value is not None and reuse_value > reuse_max:
            reuse_max = reuse_value
        reuse_adverse = bool(mixed["reuse_adverse"].get(arm))
        reuse_bar = ax_b1r.bar(
            [index + 0.17],
            [reuse_height],
            width=0.30,
            color=BLUE,
            zorder=3,
            edgecolor=LOSS if reuse_adverse else "white",
            linewidth=1.4 if reuse_adverse else 0.5,
        )
        ax_b1r.bar_label(
            reuse_bar,
            labels=[
                fmt_compact(reuse_value) if reuse_value is not None else "n/a"
            ],
            padding=3,
            fontsize=7.8,
            color=INK,
            weight="bold",
        )
    ax_b1.set_xlim(-0.55, 3.55)
    ax_b1.set_ylim(0, throughput_max * 1.45 if throughput_max > 0 else 1.0)
    ax_b1r.set_ylim(0, reuse_max * 1.45 if reuse_max > 0 else 1.0)
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels(tick_labels, fontsize=8.4)
    ax_b1.set_ylabel("TPOT-qualified throughput (tok/s)", fontsize=9.4)
    ax_b1r.set_ylabel("Reused prompt tokens (total)", fontsize=9.4)
    ax_b1.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b1r.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b1.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:.1f}")
    )
    ax_b1r.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax_b1.set_title(
        "Panel B1: TPOT-Qualified Throughput & Reuse (mixed_overlap)",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax_b1.legend(
        handles=[
            Patch(facecolor=TEAL, label="TPOT-qualified tok/s"),
            Patch(facecolor=BLUE, label="Reused prompt tokens"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=8.2,
        handlelength=0.95,
        columnspacing=0.9,
    )

    # Panel B2: no-prefix counterexample, honest check.
    no_prefix = plot_data["no_prefix"]
    base(ax_b2)
    ax_b2r = ax_b2.twinx()
    base_twin(ax_b2r)
    no_prefix_max = draw_pair_bars(
        ax_b2,
        xs,
        no_prefix["ttft_p50"],
        no_prefix["ttft_p95"],
        TEAL,
        RED,
        fmt_ms,
        fmt_ms,
        no_prefix["ttft_p50_adverse"],
        no_prefix["ttft_p95_adverse"],
    )
    throughput_points = [
        (index, no_prefix["throughput"].get(arm), arm)
        for index, arm in enumerate(ARMS)
        if no_prefix["throughput"].get(arm) is not None
    ]
    throughput_max_np = max(
        (item[1] for item in throughput_points), default=0.0
    )
    if throughput_points:
        ax_b2r.plot(
            [item[0] for item in throughput_points],
            [item[1] for item in throughput_points],
            color=BLUE,
            lw=1.2,
            alpha=0.75,
            zorder=4,
        )
        for index, value, arm in throughput_points:
            adverse = bool(no_prefix["throughput_adverse"].get(arm))
            ax_b2r.scatter(
                [index],
                [value],
                s=46,
                marker="D",
                facecolors="white",
                edgecolors=LOSS if adverse else BLUE,
                linewidths=1.6 if adverse else 1.2,
                zorder=6,
            )
    ax_b2.set_xlim(-0.55, 3.55)
    ax_b2.set_ylim(
        0, no_prefix_max * 1.62 if no_prefix_max > 0 else 1.0
    )
    ax_b2r.set_ylim(
        0,
        throughput_max_np * 1.70 if throughput_max_np > 0 else 1.0,
    )
    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels(tick_labels, fontsize=8.4)
    ax_b2.set_ylabel("All-client TTFT (ms)", fontsize=9.4)
    ax_b2r.set_ylabel("TPOT-qualified throughput (tok/s)", fontsize=9.4)
    ax_b2.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b2r.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b2r.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:.1f}")
    )
    ax_b2.set_title(
        "Panel B2: No-Prefix Counterexample (no_prefix_counterexample)",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax_b2.legend(
        handles=[
            Patch(facecolor=TEAL, label="TTFT P50"),
            Patch(facecolor=RED, label="TTFT P95"),
            Line2D(
                [],
                [],
                color=BLUE,
                marker="D",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                lw=1.2,
                markersize=5.5,
                label="TPOT tok/s",
            ),
        ],
        loc="upper right",
        frameon=False,
        ncol=3,
        fontsize=7.8,
        handlelength=0.9,
        columnspacing=0.8,
    )
    counter = plot_data["counterexamples"]
    throughput_text = " | ".join(
        f"{arm} {fmt_tps(no_prefix['throughput'].get(arm))}"
        for arm in ARMS
    )
    reuse_text = fmt_counts(
        [no_prefix["reuse"].get(arm) for arm in ARMS]
    )
    parent_text = fmt_rates(
        [no_prefix["parent_hit"].get(arm) for arm in ARMS]
    )
    wait_text = fmt_counts(
        [no_prefix["wait"].get(arm) for arm in ARMS]
    )
    evictions_text = fmt_counts(
        [no_prefix["evictions"].get(arm) for arm in ARMS]
    )
    counter_lines = "\n".join(
        [
            "No-prefix honest check "
            f"(no shared prefix; retained regressions={counter['no_prefix_regressions']})",
            f"TPOT-qualified tok/s: {throughput_text}",
            f"Reuse: {reuse_text} | Parent-hit: {parent_text}",
            f"Wait: {wait_text} | Evictions: {evictions_text}",
            "All counterexamples: "
            f"metric={counter['metric_regression']}, "
            f"interaction={counter['interaction_regression']}, "
            f"wait={counter['wait_fallthrough']}, "
            f"fail={counter['request_failure']}",
        ]
    )
    ax_b2.text(
        0.015,
        0.975,
        counter_lines,
        transform=ax_b2.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        color=INK,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="white",
            edgecolor="#d8c3bd" if counter["total"] else "#cfdadc",
            linewidth=0.8,
            alpha=0.96,
        ),
    )

    fig.text(
        0.045,
        0.068,
        (
            "B0=base | B1=+defer_v2 | B2=+step tokens | B3=+both. "
            "Lower latency better. Interaction=(B3-B2)-(B1-B0), positive=worse. "
            "Red outline=worse than B0. All regressions retained."
        ),
        color=DIM,
        fontsize=7.8,
    )
    fig.text(
        0.045,
        0.030,
        (
            f"Config: trials={trials} | slots={slots} | defer_ms={defer_ms} | "
            f"step_tokens={step_tokens} | TPOT target={tpot_text} ms | "
            f"GPU: {gpu} | Generated: {generated}"
        ),
        color=DIM,
        fontsize=7.8,
    )

    return export(fig, out_dir, "step_defer")


def parse_args(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "source",
        type=Path,
        help="summary.json path or benchmark output directory",
    )
    cli.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: directory containing summary.json)",
    )
    cli.add_argument(
        "--font",
        help="optional font family override (default: DejaVu Sans)",
    )
    return cli.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    style(args.font)
    summary_path, data = load_summary(args.source)
    plot_data = collect_step_data(data)
    out_dir = args.out_dir if args.out_dir is not None else summary_path.parent
    png, pdf = draw_step(plot_data, out_dir)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
