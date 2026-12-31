"""Draw the Feature A prefix-generated benchmark summary as a paper figure.

Usage:
    python tools/plot_prefix_generated.py <summary.json or directory> [--out-dir <dir>]

If a directory is passed, <dir>/summary.json is read. Outputs:
    <out-dir>/prefix_generated.png   (300 DPI)
    <out-dir>/prefix_generated.pdf   (vector)

--out-dir defaults to the directory containing summary.json. All plot labels
are English so the figure renders identically on Linux and Windows without a
CJK font.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D  # noqa: F401  (kept for style parity)
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#142f3b"
DIM = "#48616d"
GRID = "#dce5e6"
BG = "#f7f9f9"

ARMS = ("A0", "A1", "A2")
ARM_COLORS = {"A0": "#6f8490", "A1": "#c9861a", "A2": "#08796a"}
ARM_LABELS = {
    "A0": "A0 (Off)",
    "A1": "A1 (Prompt Only)",
    "A2": "A2 (Prompt + Answer KV)",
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
    if abs(value) >= 10000:
        return f"{value / 1000.0:.1f}k"
    return f"{value:,.0f}"


def fmt_one(value):
    return "n/a" if value is None else f"{value:.1f}"


def fmt_int(value):
    return "n/a" if value is None else f"{value:,.0f}"


def fmt_signed_int(value):
    if value is None:
        return "n/a"
    rounded = int(round(value))
    return "0" if rounded == 0 else f"{rounded:+,d}"


def fmt_signed(value, digits=1, suffix=""):
    if value is None:
        return "n/a"
    if abs(value) < 0.5 * (10 ** -digits):
        return f"{0:.{digits}f}{suffix}"
    return f"{value:+.{digits}f}{suffix}"


def gpu_label(value):
    if isinstance(value, dict):
        name = value.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return "n/a"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "n/a"


def quantile(values, percent):
    ordered = sorted(float(value) for value in values if finite_number(value))
    if not ordered:
        return None
    index = max(1, math.ceil(len(ordered) * percent / 100.0)) - 1
    return ordered[index]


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
    if not any(
        key in data
        for key in ("fixed_history", "closed_loop", "eviction_pressure")
    ):
        raise SystemExit(
            f"{path}: not a prefix_generated_bench summary.json "
            "(missing fixed_history / closed_loop / eviction_pressure)"
        )
    return path, data


def derive_blocks(samples):
    """Fallback aggregation when summary.by_arm is absent but samples exist."""
    rows = [row for row in as_list(samples) if isinstance(row, dict)]
    derived = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row.get("arm") == arm]
        if not arm_rows:
            derived[arm] = {"requests": 0}
            continue

        def total(key):
            values = [
                float(row[key])
                for row in arm_rows
                if finite_number(row.get(key))
            ]
            return sum(values)

        ttft = [
            float(row["ttft_ms"])
            for row in arm_rows
            if finite_number(row.get("ttft_ms"))
        ]
        block = {
            "requests": len(arm_rows),
            "reused_prompt_tokens_total": total("reused_prompt_tokens"),
            "prefill_tokens_total": total("prefill_tokens"),
            "ttft_ms_mean": sum(ttft) / len(ttft) if ttft else None,
            "ttft_ms_p95": quantile(ttft, 95),
            "prefix_evictions_total": total("prefix_evictions_delta"),
        }
        if any("matches_a0" in row for row in arm_rows):
            matches = sum(
                1 for row in arm_rows if row.get("matches_a0") is True
            )
            block["hash_matches_a0"] = matches
            block["hash_match_rate_a0"] = round(matches / len(arm_rows), 4)
        derived[arm] = block
    return derived


def section_blocks(section):
    section = as_dict(section)
    summary = as_dict(section.get("summary"))
    by_arm = as_dict(summary.get("by_arm"))
    blocks = {}
    derived = None
    for arm in ARMS:
        block = by_arm.get(arm)
        if not isinstance(block, dict):
            if derived is None:
                derived = derive_blocks(as_list(section.get("samples")))
            block = derived.get(arm, {})
        blocks[arm] = block
    return blocks


def followup_ttft_blocks(section):
    """Aggregate client TTFT for follow-up turns (turn >= 2) from samples."""
    rows = [row for row in as_list(as_dict(section).get("samples")) if isinstance(row, dict)]
    rows = [
        row
        for row in rows
        if finite_number(row.get("turn")) and float(row["turn"]) >= 2
    ]
    if not rows:
        return None
    values = {}
    for arm in ARMS:
        arm_rows = [
            row
            for row in rows
            if row.get("arm") == arm and finite_number(row.get("ttft_ms"))
        ]
        if not arm_rows:
            values[arm] = (None, None)
            continue
        ttft = [float(row["ttft_ms"]) for row in arm_rows]
        values[arm] = (sum(ttft) / len(ttft), quantile(ttft, 95))
    if not any(mean is not None or p95 is not None for mean, p95 in values.values()):
        return None
    return values


def reused_delta_a2_a1(section, blocks):
    summary = as_dict(as_dict(section).get("summary"))
    deltas = as_dict(summary.get("deltas_a2_minus_a1"))
    all_delta = as_dict(deltas.get("all"))
    value = to_float(all_delta.get("reused_total"))
    if value is None:
        a1 = to_float(blocks["A1"].get("reused_prompt_tokens_total"))
        a2 = to_float(blocks["A2"].get("reused_prompt_tokens_total"))
        if a1 is not None and a2 is not None:
            value = a2 - a1
    return value


def sha_match_text(block):
    matches = to_float(block.get("hash_matches_a0"))
    requests = to_float(block.get("requests"))
    rate = to_float(block.get("hash_match_rate_a0"))
    if rate is None and matches is not None and requests:
        rate = matches / requests
    if matches is not None and requests:
        percentage = 100.0 * rate if rate is not None else float("nan")
        if math.isfinite(percentage):
            return f"{int(matches)}/{int(requests)} ({percentage:.1f}%)"
        return f"{int(matches)}/{int(requests)}"
    if rate is not None:
        return f"{100.0 * rate:.1f}%"
    return "n/a"


def pressure_flags(comparison, delta_reused, delta_evictions, delta_ttft):
    def flag(key, fallback):
        value = comparison.get(key)
        return value if isinstance(value, bool) else fallback

    reuse_regressed = flag(
        "reuse_regressed",
        delta_reused is not None and delta_reused < 0,
    )
    evictions_increased = flag(
        "evictions_increased",
        delta_evictions is not None and delta_evictions > 0,
    )
    ttft_mean_increased = flag(
        "ttft_mean_increased",
        delta_ttft is not None and delta_ttft > 0,
    )
    return {
        "reuse_regressed": reuse_regressed,
        "evictions_increased": evictions_increased,
        "ttft_mean_increased": ttft_mean_increased,
    }


def collect_prefix_data(data):
    config = as_dict(data.get("config"))
    fixed = as_dict(data.get("fixed_history"))
    closed = as_dict(data.get("closed_loop"))
    pressure = as_dict(data.get("eviction_pressure"))

    fixed_blocks = section_blocks(fixed)
    closed_blocks = section_blocks(closed)
    pressure_blocks = section_blocks(pressure)
    comparison = as_dict(pressure.get("comparison"))
    pressure_cfg = as_dict(pressure.get("config"))
    main_pressure_cfg = as_dict(config.get("pressure"))

    def pcfg(key):
        value = pressure_cfg.get(key)
        if value is None:
            value = main_pressure_cfg.get(key)
        return value

    token_groups = []
    for regime, blocks in (
        ("Fixed History", fixed_blocks),
        ("Closed-Loop", closed_blocks),
    ):
        token_groups.append(
            (
                f"{regime}\nPrefill",
                {
                    arm: to_float(blocks[arm].get("prefill_tokens_total"))
                    for arm in ARMS
                },
            )
        )
        token_groups.append(
            (
                f"{regime}\nReused",
                {
                    arm: to_float(
                        blocks[arm].get("reused_prompt_tokens_total")
                    )
                    for arm in ARMS
                },
            )
        )

    ttft_groups = []
    for regime, section, blocks in (
        ("Fixed", fixed, fixed_blocks),
        ("Closed-Loop", closed, closed_blocks),
    ):
        follow = followup_ttft_blocks(section)
        if follow is None:
            for metric_name, key in (
                ("Mean", "ttft_ms_mean"),
                ("P95", "ttft_ms_p95"),
            ):
                ttft_groups.append(
                    (
                        f"{regime}\n{metric_name}",
                        {arm: to_float(blocks[arm].get(key)) for arm in ARMS},
                    )
                )
        else:
            for metric_name, index in (("Mean", 0), ("P95", 1)):
                ttft_groups.append(
                    (
                        f"{regime}\n{metric_name}",
                        {arm: follow[arm][index] for arm in ARMS},
                    )
                )

    pressure_reused = {
        arm: to_float(pressure_blocks[arm].get("reused_prompt_tokens_total"))
        for arm in ("A1", "A2")
    }
    pressure_evictions = {
        arm: to_float(pressure_blocks[arm].get("prefix_evictions_total"))
        for arm in ("A1", "A2")
    }
    reused_a1 = first_number(
        to_float(comparison.get("reused_total_a1")),
        pressure_reused["A1"],
    )
    reused_a2 = first_number(
        to_float(comparison.get("reused_total_a2")),
        pressure_reused["A2"],
    )
    evictions_a1 = first_number(
        to_float(comparison.get("evictions_a1")),
        pressure_evictions["A1"],
    )
    evictions_a2 = first_number(
        to_float(comparison.get("evictions_a2")),
        pressure_evictions["A2"],
    )
    ttft_a1 = first_number(
        to_float(comparison.get("ttft_mean_ms_a1")),
        to_float(pressure_blocks["A1"].get("ttft_ms_mean")),
    )
    ttft_a2 = first_number(
        to_float(comparison.get("ttft_mean_ms_a2")),
        to_float(pressure_blocks["A2"].get("ttft_ms_mean")),
    )
    delta_reused = first_number(
        to_float(comparison.get("reused_total_delta_a2_minus_a1")),
        (
            reused_a2 - reused_a1
            if reused_a2 is not None and reused_a1 is not None
            else None
        ),
    )
    delta_evictions = first_number(
        to_float(comparison.get("evictions_delta_a2_minus_a1")),
        (
            evictions_a2 - evictions_a1
            if evictions_a2 is not None and evictions_a1 is not None
            else None
        ),
    )
    delta_ttft = first_number(
        to_float(comparison.get("ttft_mean_ms_delta_a2_minus_a1")),
        (
            ttft_a2 - ttft_a1
            if ttft_a2 is not None and ttft_a1 is not None
            else None
        ),
    )

    fixed_delta = reused_delta_a2_a1(fixed, fixed_blocks)
    closed_delta = reused_delta_a2_a1(closed, closed_blocks)
    fixed_sha = {arm: sha_match_text(fixed_blocks[arm]) for arm in ARMS}
    closed_sha = {arm: sha_match_text(closed_blocks[arm]) for arm in ARMS}

    result = {
        "config": config,
        "generated_at": data.get("generated_at"),
        "token_groups": token_groups,
        "ttft_groups": ttft_groups,
        "fixed_delta": fixed_delta,
        "closed_delta": closed_delta,
        "fixed_sha": fixed_sha,
        "closed_sha": closed_sha,
        "pressure": {
            "config": {
                "slots": pcfg("slots"),
                "prefix_slots": pcfg("prefix_slots"),
                "prefix_tokens": pcfg("prefix_tokens"),
            },
            "reused": {"A1": reused_a1, "A2": reused_a2},
            "evictions": {"A1": evictions_a1, "A2": evictions_a2},
            "delta_reused": delta_reused,
            "delta_evictions": delta_evictions,
            "delta_ttft": delta_ttft,
            "flags": pressure_flags(
                comparison,
                delta_reused,
                delta_evictions,
                delta_ttft,
            ),
        },
    }

    values = []
    for _label, group in token_groups:
        values.extend(v for v in group.values() if v is not None)
    for _label, group in ttft_groups:
        values.extend(v for v in group.values() if v is not None)
    values.extend(result["pressure"]["reused"].values())
    values.extend(result["pressure"]["evictions"].values())
    if not values:
        raise SystemExit("summary.json contains no plottable numeric values")
    return result


def draw_arm_bars(
    ax,
    groups,
    colors,
    formatter,
    *,
    width=0.23,
    stride=0.25,
    label_size=7.6,
    highlight_best=False,
    lower_is_better=True,
):
    max_value = 0.0
    for group_index, (_label, values) in enumerate(groups):
        finite = [
            (arm, values.get(arm))
            for arm in ARMS
            if values.get(arm) is not None
        ]
        best_arm = None
        if highlight_best and finite:
            chooser = min if lower_is_better else max
            best_arm = chooser(finite, key=lambda item: item[1])[0]
        for arm_index, arm in enumerate(ARMS):
            value = values.get(arm)
            height = max(0.0, value) if value is not None else 0.0
            if value is not None and value > max_value:
                max_value = value
            x = group_index + (arm_index - 1) * stride
            is_best = arm == best_arm
            bars = ax.bar(
                [x],
                [height],
                width=width,
                color=colors[arm],
                zorder=3,
                edgecolor=INK if is_best else "white",
                linewidth=1.4 if is_best else 0.5,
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


def draw_prefix(plot_data, out_dir):
    config = plot_data["config"]
    sessions = config.get("sessions", "n/a")
    turns = config.get("turns", 3)
    slots = config.get("slots", "n/a")
    prefix_tokens = config.get("prefix_tokens", "n/a")
    max_tokens = config.get("max_tokens", "n/a")
    gpu = gpu_label(config.get("gpu"))
    generated = plot_data.get("generated_at") or "n/a"
    pressure = plot_data["pressure"]
    pressure_cfg = pressure["config"]
    turns_label = f"(2-{turns})" if isinstance(turns, int) and turns >= 2 else "(>=2)"

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19.4, 7.2),
        gridspec_kw={"width_ratios": [1.35, 1.22, 0.98]},
    )
    fig.subplots_adjust(
        top=0.765,
        bottom=0.19,
        left=0.045,
        right=0.925,
        wspace=0.30,
    )
    fig.text(
        0.045,
        0.955,
        "TokenFlow    /    PREFIX GENERATED",
        color=ARM_COLORS["A2"],
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.045,
        0.893,
        "Feature A: Multi-Turn Cache Reuse - Prompt vs Answer KV",
        fontsize=20.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.845,
        (
            "Fixed-history replay vs closed-loop continuation  |  "
            f"{sessions} sessions x {turns} turns  |  "
            "client TTFT and tight-cache eviction honesty check"
        ),
        color=DIM,
        fontsize=10.4,
    )
    fig.legend(
        handles=[
            Patch(facecolor=ARM_COLORS[arm], label=ARM_LABELS[arm])
            for arm in ARMS
        ],
        loc="upper right",
        bbox_to_anchor=(0.984, 0.963),
        frameon=False,
        ncol=3,
        fontsize=8.9,
        handlelength=1.0,
        columnspacing=1.25,
    )

    # Panel A: prefill vs reused token totals in both regimes.
    ax_a = axes[0]
    base(ax_a)
    token_max = draw_arm_bars(
        ax_a,
        plot_data["token_groups"],
        ARM_COLORS,
        fmt_compact,
        label_size=7.1,
    )
    ax_a.set_xlim(-0.52, len(plot_data["token_groups"]) - 0.48)
    ax_a.set_ylim(0, token_max * 1.42 if token_max > 0 else 1.0)
    ax_a.axvline(
        1.5,
        color=GRID,
        lw=1.0,
        linestyle=(0, (3, 3)),
        zorder=1,
    )
    ax_a.set_xticks(
        range(len(plot_data["token_groups"])),
        [label for label, _values in plot_data["token_groups"]],
        fontsize=8.4,
    )
    ax_a.set_ylabel("Total tokens across requests", fontsize=9.4)
    ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax_a.set_title(
        "Panel A: Multi-Turn Prefill vs Reused Tokens",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    annotation = "\n".join(
        [
            "A2-A1 extra reused tokens:  "
            f"Fixed {fmt_signed_int(plot_data['fixed_delta'])}  |  "
            f"Closed-loop {fmt_signed_int(plot_data['closed_delta'])}",
            "SHA256 vs A0 (Fixed):  "
            f"A1 {plot_data['fixed_sha']['A1']}  |  "
            f"A2 {plot_data['fixed_sha']['A2']}",
            "SHA256 vs A0 (Closed-loop):  "
            f"A1 {plot_data['closed_sha']['A1']}  |  "
            f"A2 {plot_data['closed_sha']['A2']}",
        ]
    )
    ax_a.text(
        0.015,
        0.975,
        annotation,
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color=INK,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#cfdadc",
            linewidth=0.8,
            alpha=0.96,
        ),
    )

    # Panel B: follow-up client TTFT mean and P95 in both regimes.
    ax_b = axes[1]
    base(ax_b)
    ttft_max = draw_arm_bars(
        ax_b,
        plot_data["ttft_groups"],
        ARM_COLORS,
        fmt_one,
        label_size=7.3,
        highlight_best=True,
        lower_is_better=True,
    )
    ax_b.set_xlim(-0.52, len(plot_data["ttft_groups"]) - 0.48)
    ax_b.set_ylim(0, ttft_max * 1.24 if ttft_max > 0 else 1.0)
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
        fontsize=8.4,
    )
    ax_b.set_ylabel("Client TTFT (ms)", fontsize=9.4)
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b.set_title(
        f"Panel B: Follow-up Turns {turns_label} Client TTFT",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )

    # Panel B2: tight-cache pressure counterexample (dual axis by metric).
    ax_c = axes[2]
    base(ax_c)
    ax_cr = ax_c.twinx()
    base_twin(ax_cr)
    bar_width = 0.30
    reused_max = 0.0
    evict_max = 0.0
    for arm, offset in (("A1", -0.17), ("A2", 0.17)):
        reused = pressure["reused"].get(arm)
        height = max(0.0, reused) if reused is not None else 0.0
        if reused is not None and reused > reused_max:
            reused_max = reused
        reused_bar = ax_c.bar(
            [offset],
            [height],
            width=bar_width,
            color=ARM_COLORS[arm],
            zorder=3,
            edgecolor="white",
            linewidth=0.5,
        )
        ax_c.bar_label(
            reused_bar,
            labels=[fmt_compact(reused) if reused is not None else "n/a"],
            padding=3,
            fontsize=7.8,
            color=INK,
            weight="bold",
        )
        evictions = pressure["evictions"].get(arm)
        evictions_height = (
            max(0.0, evictions) if evictions is not None else 0.0
        )
        if evictions is not None and evictions > evict_max:
            evict_max = evictions
        evict_bar = ax_cr.bar(
            [1 + offset],
            [evictions_height],
            width=bar_width,
            color=ARM_COLORS[arm],
            zorder=3,
            edgecolor=INK,
            linewidth=0.4,
            hatch="///",
            alpha=0.88,
        )
        ax_cr.bar_label(
            evict_bar,
            labels=[
                fmt_int(evictions) if evictions is not None else "n/a"
            ],
            padding=3,
            fontsize=7.8,
            color=INK,
            weight="bold",
        )
    ax_c.set_xlim(-0.58, 1.58)
    ax_c.set_ylim(0, reused_max * 1.62 if reused_max > 0 else 1.0)
    ax_cr.set_ylim(0, evict_max * 1.62 if evict_max > 0 else 1.0)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(
        ["Reused tokens\n(total)", "Prefix evictions\n(total)"],
        fontsize=8.4,
    )
    ax_c.set_ylabel("Reused prompt tokens (total)", fontsize=9.0)
    ax_cr.set_ylabel("Prefix evictions (total)", fontsize=9.0)
    ax_c.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_cr.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_cr.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    )
    ax_cr.tick_params(axis="y", length=0, pad=6)
    ax_c.set_title(
        "Panel B2: Tight-Cache Pressure",
        fontsize=11.8,
        weight="bold",
        loc="left",
        pad=12,
        color=INK,
    )
    flags = pressure["flags"]
    p_slots = pressure_cfg.get("slots")
    p_prefix_slots = pressure_cfg.get("prefix_slots")
    p_prefix_tokens = pressure_cfg.get("prefix_tokens")
    pressure_annotation = "\n".join(
        [
            "Tight-cache pressure:",
            f"slots={p_slots if p_slots is not None else 'n/a'}, "
            f"prefix_slots={p_prefix_slots if p_prefix_slots is not None else 'n/a'}, "
            f"prefix_tokens={p_prefix_tokens if p_prefix_tokens is not None else 'n/a'}",
            "Delta A2-A1:  "
            f"reused {fmt_signed_int(pressure['delta_reused'])}  |  "
            f"evictions {fmt_signed_int(pressure['delta_evictions'])}",
            "Delta A2-A1 mean TTFT:  "
            f"{fmt_signed(pressure['delta_ttft'], 1, ' ms')}",
            f"reuse_regressed = {flags['reuse_regressed']}",
            f"evictions_increased = {flags['evictions_increased']}",
            f"ttft_mean_increased = {flags['ttft_mean_increased']}",
        ]
    )
    ax_c.text(
        0.015,
        0.975,
        pressure_annotation,
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color=INK,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="white",
            edgecolor="#d8c3bd" if any(flags.values()) else "#cfdadc",
            linewidth=0.8,
            alpha=0.96,
        ),
    )

    fig.text(
        0.045,
        0.108,
        (
            "A0 = cache off | A1 = prompt-only prefix cache | "
            "A2 = prompt + generated answer KV.  "
            "SHA256 match compares greedy outputs against A0; "
            "black outline = lowest TTFT within each group."
        ),
        color=DIM,
        fontsize=8.3,
    )
    fig.text(
        0.045,
        0.068,
        (
            f"Config: {sessions} sessions x {turns} turns | slots={slots} | "
            f"prefix_tokens={prefix_tokens} | max_tokens={max_tokens} | "
            f"GPU: {gpu} | Generated: {generated}"
        ),
        color=DIM,
        fontsize=8.3,
    )
    fig.text(
        0.045,
        0.028,
        (
            "Tight-cache pressure intentionally uses a small slot/prefix budget: "
            "longer A2 answer KV can evict other sessions' idle KV earlier. "
            "All tradeoffs and regressions are shown honestly."
        ),
        color=DIM,
        fontsize=8.3,
    )

    return export(fig, out_dir, "prefix_generated")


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
    plot_data = collect_prefix_data(data)
    out_dir = args.out_dir if args.out_dir is not None else summary_path.parent
    png, pdf = draw_prefix(plot_data, out_dir)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
