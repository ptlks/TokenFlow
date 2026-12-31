"""Draw the Phase 3 prefix-eviction benchmark summary as paper figures.

Usage:
    python tools/plot_prefix_evict.py <summary.json or directory> [--out-dir <dir>]

If a directory is passed, <dir>/summary.json is read. Outputs:
    <out-dir>/prefix_evict.png   (300 DPI)
    <out-dir>/prefix_evict.pdf   (vector)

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
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#142f3b"
DIM = "#48616d"
GRID = "#dce5e6"
BG = "#f7f9f9"

POLICIES = ("lru", "freq", "density", "decay")
POLICY_LABELS = {
    "lru": "E0 (LRU)",
    "freq": "E1 (Freq)",
    "density": "E2 (Density)",
    "decay": "E3 (Decay)",
}
POLICY_COLORS = {
    "lru": "#6f8490",
    "freq": "#c9861a",
    "density": "#2d5baf",
    "decay": "#08796a",
}
WORKLOADS = (
    "hot_short_vs_oneshot_long",
    "hotspot_shift",
    "uniform_round_robin",
)
WORKLOAD_SHORT = {
    "hot_short_vs_oneshot_long": "Hot vs Long",
    "hotspot_shift": "Hotspot Shift",
    "uniform_round_robin": "Uniform RR",
}
WORKLOAD_LABELS = {
    "hot_short_vs_oneshot_long": "Hot Short vs One-Shot Long",
    "hotspot_shift": "Hotspot Shift",
    "uniform_round_robin": "Uniform Round-Robin",
}
LOSS = "#ad4937"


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


def first_number(*values):
    for value in values:
        if finite_number(value):
            return float(value)
    return None


def fmt_compact(value):
    if value is None:
        return "n/a"
    if abs(value) >= 1000:
        return f"{value / 1000.0:.1f}k"
    return f"{value:,.0f}"


def fmt_one(value):
    return "n/a" if value is None else f"{value:.1f}"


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


def export(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(
        pdf,
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"CreationDate": None, "ModDate": None},
    )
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
    if not isinstance(data.get("by_budget"), dict) or not data["by_budget"]:
        raise SystemExit(
            f"{path}: not a prefix_evict_bench summary.json "
            "(missing by_budget)"
        )
    return path, data


def config_budgets(summary):
    config = as_dict(summary.get("config"))
    raw = config.get("budgets")
    budgets = []
    if isinstance(raw, list):
        for value in raw:
            if finite_number(value):
                budgets.append(int(value))
    if not budgets:
        for key in as_dict(summary.get("by_budget")):
            try:
                budgets.append(int(key))
            except ValueError:
                continue
    return sorted(set(budgets))


def policy_block(table, policy):
    return as_dict(as_dict(table).get(policy))


def summary_policies(summary):
    by_budget = as_dict(summary.get("by_budget"))
    config = as_dict(summary.get("config"))
    present = set()
    configured = config.get("policies")
    if isinstance(configured, list):
        present.update(item for item in configured if isinstance(item, str))
    for budget_block in by_budget.values():
        present.update(as_dict(budget_block).keys())
    policies = [
        policy
        for policy in POLICIES
        if policy in present
        and any(policy_block(block, policy) for block in by_budget.values())
    ]
    return policies or ["lru"]


def top_block(summary, budget, policy):
    by_budget = as_dict(summary.get("by_budget"))
    return policy_block(by_budget.get(str(budget)), policy)


def workload_block(summary, workload, budget, policy):
    workloads = as_dict(summary.get("workloads"))
    entry = as_dict(workloads.get(workload))
    by_budget = as_dict(entry.get("by_budget"))
    return policy_block(by_budget.get(str(budget)), policy)


def ttft_value(block, metric):
    if metric == "mean":
        value = first_number(
            block.get("hot_ttft_ms_mean"),
            block.get("ttft_ms_mean"),
        )
    else:
        value = first_number(
            block.get("hot_ttft_ms_p95"),
            block.get("ttft_ms_p95"),
        )
    return value


def collect_plot_data(summary):
    config = as_dict(summary.get("config"))
    policies = summary_policies(summary)
    candidate_policies = [policy for policy in policies if policy != "lru"]
    budgets = config_budgets(summary)
    if not budgets:
        raise SystemExit("summary.json contains no budgets")
    tight = first_number(config.get("tight_budget"), min(budgets))
    loose = first_number(config.get("loose_budget"), max(budgets))
    tight = int(tight)
    loose = int(loose)
    if tight not in budgets:
        tight = min(budgets)
    if loose not in budgets:
        loose = max(budgets)

    token_groups = []
    for workload in WORKLOADS:
        for metric, suffix in (
            ("reused_prompt_tokens", "Reused"),
            ("prefill_tokens", "Prefill"),
        ):
            values = {}
            for policy in policies:
                block = workload_block(summary, workload, tight, policy)
                values[policy] = to_float(block.get(metric))
            token_groups.append(
                (
                    f"{WORKLOAD_SHORT.get(workload, workload)}\n{suffix}",
                    values,
                )
            )

    ttft_groups = []
    for budget, regime in ((tight, "Tight"), (loose, "Loose")):
        if budget == tight and regime == "Loose" and loose == tight:
            continue
        for metric, suffix in (("mean", "Mean"), ("p95", "P95")):
            values = {
                policy: ttft_value(top_block(summary, budget, policy), metric)
                for policy in policies
            }
            ttft_groups.append(
                (
                    f"{regime} {budget}\n{suffix}",
                    values,
                )
            )

    eviction_groups = []
    for budget, regime in ((tight, "Tight"), (loose, "Loose")):
        if budget == tight and regime == "Loose" and loose == tight:
            continue
        values = {
            policy: to_float(top_block(summary, budget, policy).get("prefix_evictions"))
            for policy in policies
        }
        eviction_groups.append((f"{regime}\n{budget}", values))

    highlight_policy = None
    for preferred in ("decay", "density", "freq"):
        if preferred in candidate_policies:
            highlight_policy = preferred
            break
    tight_highlight_notes = []
    if highlight_policy is not None:
        for workload in WORKLOADS:
            block = workload_block(summary, workload, tight, highlight_policy)
            reductions = as_dict(block.get("reduction_pct_vs_lru"))
            reused = to_float(reductions.get("reused_prompt_tokens"))
            prefill = to_float(reductions.get("prefill_tokens"))
            tight_highlight_notes.append(
                f"{WORKLOAD_SHORT.get(workload, workload)}: "
                f"reuse {fmt_signed_pct(reused)}  prefill {fmt_signed_pct(prefill)}"
            )

    preregistered = as_dict(summary.get("preregistered"))
    verdicts = as_dict(preregistered.get("verdicts"))
    verdicts = dict(verdicts)
    for policy in candidate_policies:
        if policy in verdicts:
            continue
        tight_block = top_block(summary, tight, policy)
        loose_block = top_block(summary, loose, policy)
        verdicts[policy] = {
            "tight_benefit_gate_met": bool(
                tight_block.get("benefit_gate_met")
            ),
            "loose_no_obvious_degradation": bool(
                loose_block.get("no_obvious_degradation")
            ),
            "passed": bool(
                tight_block.get("benefit_gate_met")
                and loose_block.get("no_obvious_degradation")
            ),
        }

    regression_items = as_list(preregistered.get("regression_counterexamples"))
    if not regression_items:
        regression_items = []
        for budget in budgets:
            for policy in candidate_policies:
                block = top_block(summary, budget, policy)
                for item in as_list(block.get("regressions")):
                    item = as_dict(item)
                    regression_items.append(
                        {
                            "scope": "aggregate",
                            "budget": budget,
                            "policy": policy,
                            "metric": item.get("metric"),
                            "reduction_pct": item.get("reduction_pct"),
                        }
                    )

    values = []
    for _label, group in token_groups + ttft_groups + eviction_groups:
        values.extend(v for v in group.values() if v is not None)
    if not values:
        raise SystemExit("summary.json contains no plottable numeric values")

    return {
        "config": config,
        "policies": policies,
        "generated_at": summary.get("generated_at"),
        "budgets": budgets,
        "tight": tight,
        "loose": loose,
        "token_groups": token_groups,
        "ttft_groups": ttft_groups,
        "eviction_groups": eviction_groups,
        "highlight_policy": highlight_policy,
        "tight_highlight_notes": tight_highlight_notes,
        "verdicts": verdicts,
        "regression_items": regression_items,
    }


def draw_policy_bars(
    ax,
    groups,
    policies,
    colors,
    formatter,
    *,
    width=0.24,
    stride=0.26,
    label_size=6.6,
    directions=None,
    stagger=True,
):
    max_value = 0.0
    center = (len(policies) - 1) / 2.0
    for group_index, (_label, values) in enumerate(groups):
        finite = [
            (policy, values.get(policy))
            for policy in policies
            if values.get(policy) is not None
        ]
        best_policy = None
        if finite and directions is not None:
            direction = directions[group_index]
            chooser = max if direction == "higher" else min
            best_policy = chooser(finite, key=lambda item: item[1])[0]
        for policy_index, policy in enumerate(policies):
            value = values.get(policy)
            height = max(0.0, value) if value is not None else 0.0
            if value is not None and value > max_value:
                max_value = value
            x = group_index + (policy_index - center) * stride
            is_best = policy == best_policy
            bars = ax.bar(
                [x],
                [height],
                width=width,
                color=colors.get(policy, POLICY_COLORS["lru"]),
                zorder=3,
                edgecolor=INK if is_best else "white",
                linewidth=1.4 if is_best else 0.5,
            )
            # Alternate the label height so equal-height neighbouring bars
            # never collide horizontally.
            padding = 3 + ((policy_index % 2) * 9 if stagger else 0)
            ax.bar_label(
                bars,
                labels=[
                    formatter(value) if value is not None else "n/a"
                ],
                padding=padding,
                fontsize=label_size,
                color=INK,
                weight="bold",
            )
    return max_value


def regression_text_lines(data, width=200, limit=3):
    items = data["regression_items"]
    if not items:
        return ["Regression counterexamples: none observed."]
    aggregate = [
        item
        for item in items
        if isinstance(item, dict) and item.get("scope") == "aggregate"
    ]
    shown = aggregate if aggregate else [
        item for item in items if isinstance(item, dict)
    ][:4]
    pieces = []
    for item in shown:
        reduction = item.get("reduction_pct")
        reduction_text = (
            f"{reduction:+.1f}%"
            if finite_number(reduction)
            else "n/a"
        )
        pieces.append(
            f"{item.get('scope', 'n/a')}/{item.get('policy', 'n/a')}"
            f"@{item.get('budget', 'n/a')} {item.get('metric', 'n/a')} "
            f"{reduction_text}"
        )
    prefix = (
        "Regression counterexamples (aggregate): "
        if aggregate
        else "Workload regression counterexamples: "
    )
    text = prefix + "; ".join(pieces)
    hidden = len(items) - len(shown)
    if hidden > 0:
        text += f"; +{hidden} more in report.md"
    lines = textwrap.wrap(text, width=width)
    return lines[:limit] + (
        [f"... ({len(lines) - limit} wrapped lines omitted; see report.md)"]
        if len(lines) > limit
        else []
    )


def draw_prefix_evict(plot_data, out_dir):
    config = plot_data["config"]
    policies = plot_data["policies"]
    highlight_policy = plot_data.get("highlight_policy")
    tight = plot_data["tight"]
    loose = plot_data["loose"]
    budgets = plot_data["budgets"]
    trials = config.get("trials", "n/a")
    max_tokens = config.get("max_tokens", "n/a")
    slots = config.get("slots", "n/a")
    prefix_slots = config.get("prefix_slots", "n/a")
    gpu = gpu_name(config.get("gpu"))
    generated = plot_data.get("generated_at") or "n/a"

    gate_text = (
        "Pre-registered gate: tight-budget aggregate across all 3 workloads vs E0 "
        ">= 5% in reused or prefill tokens, no workload reused regression > 10%; "
        "loose-budget no metric worsens by >= 5%. All regressions retained."
    )
    footer_lines = [
        *textwrap.wrap(gate_text, width=205),
        *regression_text_lines(plot_data, width=205, limit=2),
        (
            f"Config: budgets={','.join(str(b) for b in budgets)} "
            f"(tight={tight}, loose={loose}) | trials={trials} | "
            f"max_tokens={max_tokens} | slots={slots} | prefix_slots={prefix_slots} | "
            f"prefix_generated=True | GPU: {gpu} | Generated: {generated}"
        ),
    ]
    footer_lines = footer_lines[:6]

    policy_count = len(policies)
    fig_width = 22.8 if policy_count >= 4 else 19.8
    fig_height = 9.3 if policy_count >= 4 else 8.6
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(fig_width, fig_height),
        gridspec_kw={"width_ratios": [1.88, 1.12, 0.98]},
    )
    fig.subplots_adjust(
        top=0.775,
        bottom=0.275,
        left=0.042,
        right=0.972,
        wspace=0.32,
    )
    fig.text(
        0.042,
        0.965,
        "TokenFlow    /    PHASE 3 PREFIX EVICTION",
        color=POLICY_COLORS.get(
            highlight_policy or "density",
            POLICY_COLORS["decay"],
        ),
        weight="bold",
        fontsize=11,
    )
    title = "Cost-Aware Prefix Eviction: " + " vs ".join(
        POLICY_LABELS.get(policy, policy).replace(" (", " ").replace(")", "")
        for policy in policies
    )
    fig.text(
        0.042,
        0.902,
        title,
        fontsize=19.5 if policy_count >= 4 else 20.0,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.042,
        0.852,
        (
            "Feature A generated KV enabled  |  fixed-history replay with identical "
            "input sequence and access order  |  tight vs loose prefix budget"
        ),
        color=DIM,
        fontsize=10.1,
    )
    fig.legend(
        handles=[
            Patch(
                facecolor=POLICY_COLORS.get(policy, POLICY_COLORS["lru"]),
                label=POLICY_LABELS.get(policy, policy),
            )
            for policy in policies
        ],
        loc="upper right",
        bbox_to_anchor=(0.982, 0.970),
        frameon=False,
        ncol=policy_count,
        fontsize=8.4 if policy_count >= 4 else 8.9,
        handlelength=1.0,
        columnspacing=1.15,
    )

    # Panel A: tight-budget reused/prefill tokens per workload segment.
    ax_a = axes[0]
    base(ax_a)
    directions = []
    for _label, values in plot_data["token_groups"]:
        directions.append("higher" if "Reused" in _label else "lower")
    token_max = draw_policy_bars(
        ax_a,
        plot_data["token_groups"],
        policies,
        POLICY_COLORS,
        fmt_compact,
        width=0.18 if policy_count >= 4 else 0.23,
        stride=0.23 if policy_count >= 4 else 0.26,
        label_size=6.1 if policy_count >= 4 else 6.6,
        directions=directions,
    )
    ax_a.set_xlim(-0.55, len(plot_data["token_groups"]) - 0.45)
    ax_a.set_ylim(0, token_max * 1.52 if token_max > 0 else 1.0)
    for divider in (1.5, 3.5):
        ax_a.axvline(
            divider,
            color=GRID,
            lw=1.0,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
    ax_a.set_xticks(
        range(len(plot_data["token_groups"])),
        [label for label, _values in plot_data["token_groups"]],
        fontsize=7.8,
    )
    ax_a.set_ylabel("Total tokens across requests", fontsize=9.3)
    ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax_a.set_title(
        f"Panel A: Tight Budget {tight} - Reused vs Prefill Tokens",
        fontsize=11.5,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    if highlight_policy is not None and plot_data["tight_highlight_notes"]:
        highlight_label = POLICY_LABELS.get(highlight_policy, highlight_policy)
        ax_a.text(
            0.015,
            0.975,
            "\n".join(
                [f"{highlight_label} vs E0 (LRU), tight budget:"]
                + plot_data["tight_highlight_notes"]
            ),
            transform=ax_a.transAxes,
            ha="left",
            va="top",
            fontsize=6.4 if policy_count >= 4 else 6.8,
            color=INK,
            zorder=8,
            bbox=dict(
                boxstyle="round,pad=0.30",
                facecolor="white",
                edgecolor="#cfdadc",
                linewidth=0.8,
                alpha=0.96,
            ),
        )

    # Panel B: hot-session follow-up client TTFT mean/P95 at both budgets.
    ax_b = axes[1]
    base(ax_b)
    ttft_max = draw_policy_bars(
        ax_b,
        plot_data["ttft_groups"],
        policies,
        POLICY_COLORS,
        fmt_one,
        width=0.16 if policy_count >= 4 else 0.21,
        stride=0.22 if policy_count >= 4 else 0.25,
        label_size=6.0 if policy_count >= 4 else 6.5,
        directions=["lower"] * len(plot_data["ttft_groups"]),
    )
    ax_b.set_xlim(-0.55, len(plot_data["ttft_groups"]) - 0.45)
    ax_b.set_ylim(0, ttft_max * 1.30 if ttft_max > 0 else 1.0)
    if len(plot_data["ttft_groups"]) >= 4:
        ax_b.axvline(
            1.5,
            color=GRID,
            lw=1.0,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
    ax_b.set_xticks(
        range(len(plot_data["ttft_groups"])),
        [label for label, _values in plot_data["ttft_groups"]],
        fontsize=7.8,
    )
    ax_b.set_ylabel("Client TTFT (ms)", fontsize=9.3)
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b.set_title(
        "Panel B: Hot-Session TTFT (Mean / P95)",
        fontsize=11.5,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )

    # Panel B2: prefix evictions and pre-registered verdicts.
    ax_c = axes[2]
    base(ax_c)
    eviction_max = draw_policy_bars(
        ax_c,
        plot_data["eviction_groups"],
        policies,
        POLICY_COLORS,
        fmt_int,
        width=0.22 if policy_count >= 4 else 0.26,
        stride=0.26 if policy_count >= 4 else 0.29,
        label_size=6.7 if policy_count >= 4 else 7.2,
        directions=["lower"] * len(plot_data["eviction_groups"]),
    )
    ax_c.set_xlim(-0.58, len(plot_data["eviction_groups"]) - 0.42)
    ax_c.set_ylim(0, eviction_max * 1.80 if eviction_max > 0 else 1.0)
    ax_c.set_xticks(
        range(len(plot_data["eviction_groups"])),
        [label for label, _values in plot_data["eviction_groups"]],
        fontsize=8.0,
    )
    ax_c.set_ylabel("Prefix evictions (total)", fontsize=9.0)
    ax_c.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_c.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax_c.set_title(
        "Panel B2: Prefix Evictions & Gate Verdicts",
        fontsize=11.5,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    verdict_lines = ["Pre-registered verdicts:"]
    candidates = [policy for policy in policies if policy != "lru"]
    for policy in candidates:
        verdict = as_dict(plot_data["verdicts"].get(policy))
        label = POLICY_LABELS.get(policy, policy)
        if not verdict:
            verdict_lines.append(f"{label}: n/a")
            continue
        aggregate_benefit = verdict.get(
            "tight_aggregate_benefit_met",
            verdict.get("tight_benefit_gate_met"),
        )
        loose_guard = bool(verdict.get("loose_no_obvious_degradation"))
        passed = bool(verdict.get("passed"))
        severe_ok = verdict.get("tight_no_severe_reuse_regression")
        if severe_ok is None:
            verdict_lines.append(
                f"{label}: benefit={bool(aggregate_benefit)}, "
                f"loose-guard={loose_guard} -> "
                f"{'PASS' if passed else 'FAIL'}"
            )
        else:
            verdict_lines.append(
                f"{label}: benefit={bool(aggregate_benefit)}, "
                f"severe-ok={bool(severe_ok)}, loose-guard={loose_guard} -> "
                f"{'PASS' if passed else 'FAIL'}"
            )
    regression_count = len(plot_data["regression_items"])
    verdict_lines.append(
        f"Regression counterexamples: {regression_count} (see report.md)"
    )
    has_failure = any(
        not bool(as_dict(plot_data["verdicts"].get(policy)).get("passed", False))
        for policy in candidates
    )
    ax_c.text(
        0.02,
        0.975,
        "\n".join(verdict_lines),
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=6.3 if policy_count >= 4 else 6.7,
        color=INK,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor=(
                "#d8c3bd"
                if has_failure or regression_count > 0
                else "#cfdadc"
            ),
            linewidth=0.8,
            alpha=0.96,
        ),
    )

    footer_y = 0.195
    footer_step = min(
        0.030,
        max(0.018, (footer_y - 0.035) / max(1, len(footer_lines) - 1)),
    )
    for index, line in enumerate(footer_lines):
        fig.text(
            0.042,
            footer_y - index * footer_step,
            line,
            color=DIM,
            fontsize=7.2,
        )

    return export(fig, out_dir, "prefix_evict")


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
    plot_data = collect_plot_data(data)
    out_dir = args.out_dir if args.out_dir is not None else summary_path.parent
    png, pdf = draw_prefix_evict(plot_data, out_dir)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
