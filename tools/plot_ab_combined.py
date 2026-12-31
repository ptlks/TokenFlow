"""Draw the A+B+E2 combined-stack benchmark summary as paper figures.

Usage:
    python tools/plot_ab_combined.py <summary.json or directory> [--out-dir <dir>]

If a directory is passed, <dir>/summary.json is read. Outputs:
    <out-dir>/ab_combined.png   (300 DPI)
    <out-dir>/ab_combined.pdf   (vector)

--out-dir defaults to the directory containing summary.json. All plot labels
are English so the figure renders identically on Linux and Windows without a
CJK font.
"""
import argparse
import json
import math
from pathlib import Path
import textwrap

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

ARMS = ("C1_base", "A_only", "AB_lru", "ABE_density")
EVICT_META = {
    "freq": ("E1", "Freq Eviction (E1)", "freq eviction", "ABE_freq"),
    "density": ("E2", "Density Eviction (E2)", "density eviction", "ABE_density"),
    "decay": ("E3", "Decay Eviction (E3)", "decay eviction", "ABE_decay"),
}


def evict_meta(config):
    policy = str(as_dict(config).get("evict_policy") or "density").strip().lower()
    return EVICT_META.get(policy, EVICT_META["density"])


def arm_ticks(config):
    tag, _title, _short, display = evict_meta(config)
    return (
        "C1_base\nInput Prefix",
        "A_only\n+Generated KV",
        "AB_lru\nA+B (LRU)",
        f"{display}\nA+B+{tag}",
    )
BLUE = "#2d5baf"
TEAL = "#08796a"
AMBER = "#c9861a"
RED = "#ad4937"
SLATE = "#6f8490"
LOSS = "#ad4937"

METRIC_SHORT = {
    "reused_prompt_tokens_total": "reuse",
    "prefill_tokens_total": "prefill",
    "followup_ttft_p50_ms": "TTFT P50",
    "followup_ttft_p95_ms": "TTFT P95",
    "background_sse_gap_p95_ms": "BG P95",
    "background_sse_gap_p99_ms": "BG P99",
    "tpot_qualified_throughput_tps": "TPOT tps",
    "total_output_throughput_tps": "total tps",
    "parent_hit_count": "parent_hit",
    "wait_fallthrough_total": "wait fall",
    "prefix_fallbacks": "fallback",
    "prefix_evictions": "evict",
    "failed_requests": "failures",
}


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
            "font.size": 10.0,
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


def fmt_compact(value):
    if value is None:
        return "n/a"
    if abs(value) >= 10000:
        return f"{value / 1000.0:.1f}k"
    return f"{value:,.0f}"


def fmt_ms(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_ms_compact(value):
    if value is None:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def fmt_axis_compact(value):
    if abs(value) >= 1000:
        scaled = value / 1000.0
        if abs(scaled - round(scaled)) < 0.05:
            return f"{scaled:.0f}k"
        return f"{scaled:.1f}k"
    return f"{value:.0f}"


def fmt_tps(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_int(value):
    return "n/a" if value is None else f"{value:,.0f}"


def fmt_signed_pct(value, digits=1):
    if value is None:
        return "n/a"
    if abs(value) < 0.5 * (10 ** -digits):
        return f"{0:.{digits}f}%"
    return f"{value:+.{digits}f}%"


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
    tolerance = 1e-9
    delta = value - baseline
    if direction == "higher_is_better":
        return delta < -tolerance
    if direction == "lower_is_better":
        return delta > tolerance
    return False


def metric_map(by_arm, metric):
    return {
        arm: to_float(as_dict(by_arm.get(arm)).get(metric))
        for arm in ARMS
    }


def regression_items(summary, arm):
    comparisons = as_dict(summary.get("comparisons"))
    comparison = as_dict(comparisons.get(arm))
    items = []
    for entry in as_list(comparison.get("regressions")):
        entry = as_dict(entry)
        metric = entry.get("metric")
        if metric is not None:
            items.append(
                {
                    "metric": metric,
                    "reduction_pct": to_float(entry.get("reduction_pct")),
                }
            )
    if items:
        return items
    entries = as_list(as_dict(summary.get("counterexamples")).get("entries"))
    for entry in entries:
        entry = as_dict(entry)
        if (
            entry.get("type") == "metric_regression"
            and entry.get("scope") == "aggregate"
            and entry.get("arm") == arm
        ):
            items.append(
                {
                    "metric": entry.get("metric"),
                    "reduction_pct": to_float(entry.get("reduction_pct")),
                }
            )
    return items


def collect_plot_data(data):
    config = as_dict(data.get("config"))
    by_arm = as_dict(data.get("by_arm"))
    if not by_arm:
        by_arm = as_dict(as_dict(data.get("aggregate")).get("by_arm"))
    missing = [arm for arm in ARMS if not as_dict(by_arm.get(arm))]
    if missing:
        raise SystemExit(
            "summary.json is missing by_arm metrics for: "
            + ", ".join(missing)
        )

    prefill = metric_map(by_arm, "prefill_tokens_total")
    reused = metric_map(by_arm, "reused_prompt_tokens_total")
    evictions = metric_map(by_arm, "prefix_evictions")
    fallbacks = metric_map(by_arm, "prefix_fallbacks")
    ttft_p50 = metric_map(by_arm, "followup_ttft_p50_ms")
    ttft_p95 = metric_map(by_arm, "followup_ttft_p95_ms")
    bg_p95 = metric_map(by_arm, "background_sse_gap_p95_ms")
    bg_p99 = metric_map(by_arm, "background_sse_gap_p99_ms")
    tpot_tps = metric_map(by_arm, "tpot_qualified_throughput_tps")
    total_tps = metric_map(by_arm, "total_output_throughput_tps")
    peak = metric_map(by_arm, "peak_step_tokens")
    parent_hit = metric_map(by_arm, "parent_hit_count")
    wait_fall = metric_map(by_arm, "wait_fallthrough_total")

    base_reused = reused.get("C1_base")
    reuse_change = {}
    for arm in ARMS:
        value = reused.get(arm)
        if value is None or base_reused is None or abs(base_reused) < 1e-12:
            reuse_change[arm] = None
        else:
            reuse_change[arm] = (value - base_reused) / abs(base_reused) * 100.0

    regressions_by_arm = {
        arm: regression_items(data, arm)
        for arm in ARMS
        if arm != "C1_base"
    }
    any_regressions = any(regressions_by_arm.values())

    values = []
    for group in (
        prefill,
        reused,
        ttft_p50,
        ttft_p95,
        bg_p95,
        tpot_tps,
        peak,
    ):
        values.extend(value for value in group.values() if value is not None)
    if not values:
        raise SystemExit("summary.json contains no plottable numeric values")

    return {
        "config": config,
        "generated_at": data.get("generated_at"),
        "by_arm": by_arm,
        "prefill": prefill,
        "reused": reused,
        "evictions": evictions,
        "fallbacks": fallbacks,
        "ttft_p50": ttft_p50,
        "ttft_p95": ttft_p95,
        "bg_p95": bg_p95,
        "bg_p99": bg_p99,
        "tpot_tps": tpot_tps,
        "total_tps": total_tps,
        "peak": peak,
        "parent_hit": parent_hit,
        "wait_fall": wait_fall,
        "reuse_change": reuse_change,
        "regressions_by_arm": regressions_by_arm,
        "any_regressions": any_regressions,
        "sha_agreement": as_dict(data.get("sha256_agreement")),
    }


def draw_grouped_bars(
    ax,
    series,
    *,
    width,
    stride,
    label_size,
    adverse_maps=None,
):
    """Draw grouped bars; series = (values, color, formatter, label)."""
    max_value = 0.0
    for arm_index, arm in enumerate(ARMS):
        for series_index, (values, color, formatter, _label) in enumerate(series):
            value = values.get(arm)
            height = max(0.0, value) if value is not None else 0.0
            if value is not None and height > max_value:
                max_value = height
            offset = (series_index - (len(series) - 1) / 2.0) * stride
            adverse = False
            if adverse_maps is not None and arm != "C1_base":
                adverse_map = adverse_maps.get(series_index) or {}
                adverse = bool(adverse_map.get(arm))
            bars = ax.bar(
                [arm_index + offset],
                [height],
                width=width,
                color=color,
                zorder=3,
                edgecolor=LOSS if adverse else "white",
                linewidth=1.4 if adverse else 0.5,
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


def draw_panel_a(ax, plot_data):
    base(ax)
    xs = list(range(len(ARMS)))
    values_prefill = plot_data["prefill"]
    values_reused = plot_data["reused"]
    adverse_prefill = {
        arm: is_adverse(
            values_prefill.get(arm),
            values_prefill.get("C1_base"),
            "lower_is_better",
        )
        for arm in ARMS
    }
    adverse_reused = {
        arm: is_adverse(
            values_reused.get(arm),
            values_reused.get("C1_base"),
            "higher_is_better",
        )
        for arm in ARMS
    }
    max_value = draw_grouped_bars(
        ax,
        (
            (values_prefill, BLUE, fmt_compact, "Prefill tokens"),
            (values_reused, TEAL, fmt_compact, "Reused prompt tokens"),
        ),
        width=0.32,
        stride=0.35,
        label_size=7.4,
        adverse_maps={0: adverse_prefill, 1: adverse_reused},
    )
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, max_value * 1.62 if max_value > 0 else 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(arm_ticks(plot_data["config"]), fontsize=8.2)
    ax.set_ylabel("Prompt tokens (total)", fontsize=9.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: fmt_axis_compact(value))
    )
    ax.set_title(
        "Panel A: Prefix Reuse & Prefill",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="Prefill tokens"),
            Patch(facecolor=TEAL, label="Reused prompt tokens"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=7.4,
        handlelength=0.9,
        columnspacing=0.8,
    )
    for index, arm in enumerate(ARMS):
        change = plot_data["reuse_change"].get(arm)
        evictions = plot_data["evictions"].get(arm)
        if arm == "C1_base":
            text = f"Baseline\nevict {fmt_int(evictions)}"
        else:
            change_text = (
                f"reuse {fmt_signed_pct(change)}"
                if change is not None
                else "reuse n/a"
            )
            text = f"{change_text}\nevict {fmt_int(evictions)}"
        ax.annotate(
            text,
            xy=(index, 0.80),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="center",
            fontsize=6.9,
            color=INK,
            linespacing=1.15,
            zorder=9,
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="white",
                edgecolor="#cfdadc",
                linewidth=0.6,
                alpha=0.94,
            ),
        )


def draw_panel_b(ax, plot_data):
    base(ax)
    xs = list(range(len(ARMS)))
    ttft_p50 = plot_data["ttft_p50"]
    ttft_p95 = plot_data["ttft_p95"]
    bg_p95 = plot_data["bg_p95"]
    adverse_maps = {}
    for series_index, values in (
        (0, ttft_p50),
        (1, ttft_p95),
        (2, bg_p95),
    ):
        adverse_maps[series_index] = {
            arm: is_adverse(
                values.get(arm), values.get("C1_base"), "lower_is_better"
            )
            for arm in ARMS
        }
    max_value = draw_grouped_bars(
        ax,
        (
            (ttft_p50, TEAL, fmt_ms_compact, "TTFT P50"),
            (ttft_p95, RED, fmt_ms_compact, "TTFT P95"),
            (bg_p95, BLUE, fmt_ms_compact, "BG SSE P95"),
        ),
        width=0.24,
        stride=0.27,
        label_size=6.1,
        adverse_maps=adverse_maps,
    )
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, max_value * 1.36 if max_value > 0 else 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(arm_ticks(plot_data["config"]), fontsize=8.2)
    ax.set_ylabel("Latency (ms)", fontsize=9.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_title(
        "Panel B: Follow-up TTFT & BG SSE Gap",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax.legend(
        handles=[
            Patch(facecolor=TEAL, label="Follow-up TTFT P50"),
            Patch(facecolor=RED, label="Follow-up TTFT P95"),
            Patch(facecolor=BLUE, label="BG decode SSE gap P95"),
        ],
        loc="upper right",
        frameon=False,
        ncol=3,
        fontsize=6.9,
        handlelength=0.85,
        columnspacing=0.65,
    )


def counterexample_text(plot_data):
    _tag, _title, _short, display4 = evict_meta(plot_data["config"])
    lines = ["Honest counterexamples vs C1_base:"]
    for arm in ("A_only", "AB_lru", "ABE_density"):
        label = display4 if arm == "ABE_density" else arm
        items = plot_data["regressions_by_arm"].get(arm) or []
        if not items:
            lines.append(f"{label}: none detected")
            continue
        parts = []
        for item in items:
            metric = item.get("metric") or "metric"
            short = METRIC_SHORT.get(metric, metric)
            pct = item.get("reduction_pct")
            if finite_number(pct):
                parts.append(f"{short} {pct:+.1f}%")
            else:
                parts.append(short)
        wrapped = textwrap.wrap(
            f"{label}: " + ", ".join(parts),
            width=47,
            subsequent_indent="  ",
        )
        lines.extend(wrapped)
    if len(lines) > 11:
        hidden = len(lines) - 10
        lines = lines[:10] + [f"... (+{hidden} more lines in report.md)"]
    return "\n".join(lines)


def draw_panel_c(ax, plot_data):
    base(ax)
    ax_r = ax.twinx()
    base_twin(ax_r)
    xs = list(range(len(ARMS)))
    throughput = plot_data["tpot_tps"]
    peak = plot_data["peak"]
    adverse_throughput = {
        arm: is_adverse(
            throughput.get(arm),
            throughput.get("C1_base"),
            "higher_is_better",
        )
        for arm in ARMS
    }
    throughput_max = 0.0
    for index, arm in enumerate(ARMS):
        value = throughput.get(arm)
        height = max(0.0, value) if value is not None else 0.0
        if value is not None and height > throughput_max:
            throughput_max = height
        adverse = bool(adverse_throughput.get(arm)) and arm != "C1_base"
        bar = ax.bar(
            [index],
            [height],
            width=0.44,
            color=TEAL,
            zorder=3,
            edgecolor=LOSS if adverse else "white",
            linewidth=1.4 if adverse else 0.5,
        )
        ax.bar_label(
            bar,
            labels=[fmt_tps(value, 2) if value is not None else "n/a"],
            padding=3,
            fontsize=7.4,
            color=INK,
            weight="bold",
        )
    peak_points = [
        (index, peak.get(arm), arm)
        for index, arm in enumerate(ARMS)
        if peak.get(arm) is not None
    ]
    peak_max = max((item[1] for item in peak_points), default=0.0)
    if peak_points:
        ax_r.plot(
            [item[0] for item in peak_points],
            [item[1] for item in peak_points],
            color=BLUE,
            lw=1.3,
            alpha=0.8,
            zorder=4,
        )
        for index, value, _arm in peak_points:
            ax_r.scatter(
                [index],
                [value],
                s=48,
                marker="D",
                facecolors="white",
                edgecolors=BLUE,
                linewidths=1.3,
                zorder=6,
            )
            ax_r.annotate(
                fmt_int(value),
                xy=(index, value),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=BLUE,
                weight="bold",
                zorder=7,
            )
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, throughput_max * 1.80 if throughput_max > 0 else 1.0)
    ax_r.set_ylim(
        0, peak_max * 1.55 if peak_max > 0 else 1.0
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(arm_ticks(plot_data["config"]), fontsize=8.2)
    ax.set_ylabel("TPOT-qualified throughput (tok/s)", fontsize=9.4)
    ax_r.set_ylabel("Peak step tokens", fontsize=9.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_r.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:.0f}")
    )
    ax_r.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax.set_title(
        "Panel C: TPOT-Qualified Throughput & Peak Step",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    ax.legend(
        handles=[
            Patch(facecolor=TEAL, label="TPOT-qualified tok/s"),
            Line2D(
                [],
                [],
                color=BLUE,
                marker="D",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                lw=1.2,
                markersize=5.5,
                label="peak_step_tokens",
            ),
        ],
        loc="upper right",
        frameon=False,
        ncol=1,
        fontsize=7.0,
        handlelength=0.9,
    )
    ax.text(
        0.015,
        0.975,
        counterexample_text(plot_data),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color=INK,
        linespacing=1.18,
        zorder=10,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="white",
            edgecolor=(
                "#d8c3bd" if plot_data["any_regressions"] else "#cfdadc"
            ),
            linewidth=0.8,
            alpha=0.96,
        ),
    )


def draw_combined(plot_data, out_dir):
    config = plot_data["config"]
    trials = config.get("trials", "n/a")
    slots = config.get("slots", "n/a")
    prefix_slots = config.get("prefix_slots", "n/a")
    chunk_tokens = config.get("chunk_tokens", "n/a")
    budget = config.get("budget", "n/a")
    prefix_tokens = config.get("prefix_tokens", "n/a")
    max_tokens = config.get("max_tokens", "n/a")
    tpot_target = to_float(config.get("tpot_target_ms"))
    tpot_text = "n/a" if tpot_target is None else f"{tpot_target:.1f}"
    gpu = gpu_name(config.get("gpu"))
    generated = plot_data.get("generated_at") or "n/a"

    tag, evict_title, evict_short, _display4 = evict_meta(config)
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 7.4))
    fig.subplots_adjust(
        top=0.80,
        bottom=0.18,
        left=0.055,
        right=0.925,
        wspace=0.30,
    )
    fig.text(
        0.040,
        0.955,
        f"TokenFlow    /    A+B+{tag} FULL-STACK COMBINED",
        color=BLUE,
        weight="bold",
        fontsize=10.8,
    )
    fig.text(
        0.040,
        0.900,
        (
            "Feature Stack Interaction: Generated KV (A) + "
            f"Defer/Step (B) + {evict_title}"
        ),
        fontsize=18.2,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.040,
        0.850,
        (
            f"fcfs | slots={slots}, prefix_slots={prefix_slots}, "
            f"chunk={chunk_tokens}, budget={budget}, "
            f"prefix_tokens={prefix_tokens} | {trials} trials x 4 arms | "
            f"TPOT target={tpot_text} ms | GPU: {gpu}"
        ),
        color=DIM,
        fontsize=9.4,
    )

    draw_panel_a(axes[0], plot_data)
    draw_panel_b(axes[1], plot_data)
    draw_panel_c(axes[2], plot_data)

    fig.text(
        0.040,
        0.075,
        (
            "A = generated-answer KV retention | "
            f"B = prefix_defer_v2 + step_tokens=64 | {tag} = {evict_short}.  "
            "Red outline = worse than C1_base in that metric's direction."
        ),
        color=DIM,
        fontsize=7.6,
    )
    fig.text(
        0.040,
        0.035,
        (
            f"Config: trials={trials} | max_tokens={max_tokens} | "
            f"prefix_tokens={prefix_tokens} | TPOT target={tpot_text} ms | "
            f"GPU: {gpu} | Generated: {generated} | "
            "All single-metric regressions retained."
        ),
        color=DIM,
        fontsize=7.6,
    )
    return export(fig, out_dir, "ab_combined")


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
    summary_path, data = resolve_source(args.source)
    plot_data = collect_plot_data(data)
    out_dir = args.out_dir if args.out_dir is not None else summary_path.parent
    png, pdf = draw_combined(plot_data, out_dir)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
