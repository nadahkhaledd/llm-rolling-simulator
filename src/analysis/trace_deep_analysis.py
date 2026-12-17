#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    print("ERROR: matplotlib not found.")
    sys.exit(1)


TYPES = ["Summarization", "Conversational", "Code Generation",
         "Translation", "Math Solving"]  # skip Other (always 0)

COLORS = {
    "Summarization":    "#2196F3",
    "Code Generation":  "#4CAF50",
    "Translation":      "#FF9800",
    "Math Solving":     "#9C27B0",
    "Conversational":   "#795548",
}


def load_bucketed(path: Path) -> dict:
    data: dict[int, dict[str, dict]] = defaultdict(lambda: defaultdict(
        lambda: {"count": 0, "ctx": 0, "gen": 0, "tokens": 0}
    ))
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            w = int(row["window_index"])
            qt = row["query_type"]
            if qt == "Other":
                continue
            data[w][qt]["count"] = int(row["count"])
            data[w][qt]["ctx"] = int(row["total_context_tokens"])
            data[w][qt]["gen"] = int(row["total_generated_tokens"])
            data[w][qt]["tokens"] = int(row["total_tokens"])
    return dict(data)


def plot_mix_stability(data: dict, out_dir: Path) -> None:
    windows = sorted(data.keys())
    n = len(windows)

    # Compute percentage share per window
    shares = {qt: [] for qt in TYPES}
    for w in windows:
        total = sum(data[w].get(qt, {}).get("count", 0) for qt in TYPES)
        for qt in TYPES:
            c = data[w].get(qt, {}).get("count", 0)
            shares[qt].append(100 * c / total if total > 0 else 0)

    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = [0.0] * n
    for qt in TYPES:
        ax.fill_between(range(n), bottom,
                        [b + s for b, s in zip(bottom, shares[qt])],
                        label=qt, color=COLORS[qt], alpha=0.8)
        bottom = [b + s for b, s in zip(bottom, shares[qt])]

    ax.set_title("Demand Mix Stability — % Share per 5-min Window", fontsize=13)
    ax.set_xlabel("Window Index (5-min)")
    ax.set_ylabel("Share (%)")
    ax.set_xlim(0, n - 1)
    ax.set_ylim(0, 100)
    # x-axis labels every 2 hours
    step = 24
    ticks = list(range(0, n, step))
    labels = [f"{(w * 5) // 60:02d}:00" for w in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_dir / "plot6_mix_stability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir / 'plot6_mix_stability.png'}")


def compute_burstiness(data: dict) -> dict[str, dict]:
    windows = sorted(data.keys())
    stats = {}
    for qt in TYPES:
        counts = [data[w].get(qt, {}).get("count", 0) for w in windows]
        n = len(counts)
        mean = sum(counts) / n
        var = sum((c - mean) ** 2 for c in counts) / n
        std = math.sqrt(var)
        cv = std / mean if mean > 0 else 0
        stats[qt] = {
            "mean": mean, "std": std, "cv": cv,
            "min": min(counts), "max": max(counts),
            "peak_trough_ratio": max(counts) / min(counts) if min(counts) > 0 else float("inf"),
        }
    return stats


def plot_burstiness(stats: dict, out_dir: Path) -> None:
    types_sorted = sorted(TYPES, key=lambda qt: stats[qt]["cv"], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # CV bars
    cvs = [stats[qt]["cv"] for qt in types_sorted]
    colors = [COLORS[qt] for qt in types_sorted]
    bars = ax1.barh(range(len(types_sorted)), cvs, color=colors)
    ax1.set_yticks(range(len(types_sorted)))
    ax1.set_yticklabels(types_sorted)
    ax1.invert_yaxis()
    ax1.set_xlabel("Coefficient of Variation (σ/μ)")
    ax1.set_title("Per-Type Burstiness (CV)", fontsize=12)
    for bar, val in zip(bars, cvs):
        ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=10)

    # Peak/trough ratio bars
    ratios = [stats[qt]["peak_trough_ratio"] for qt in types_sorted]
    bars = ax2.barh(range(len(types_sorted)), ratios, color=colors)
    ax2.set_yticks(range(len(types_sorted)))
    ax2.set_yticklabels(types_sorted)
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak / Trough Ratio")
    ax2.set_title("Peak-to-Trough Swing", fontsize=12)
    for bar, val in zip(bars, ratios):
        ax2.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}×", va="center", fontsize=10)

    fig.suptitle("Demand Variability by Query Type", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "plot7_burstiness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir / 'plot7_burstiness.png'}")


def ewma_track(data: dict, alpha: float) -> dict[str, list[float]]:
    windows = sorted(data.keys())
    forecasts = {qt: [] for qt in TYPES}
    for qt in TYPES:
        actual = [data[w].get(qt, {}).get("count", 0) for w in windows]
        ewma = [float(actual[0])]
        for i in range(1, len(actual)):
            ewma.append(alpha * actual[i - 1] + (1 - alpha) * ewma[-1])
        forecasts[qt] = ewma
    return forecasts


def compute_mape(actual: list, forecast: list) -> float:
    errors = []
    for a, f in zip(actual, forecast):
        if a > 0:
            errors.append(abs(a - f) / a)
    return 100 * sum(errors) / len(errors) if errors else 0


def plot_ewma(data: dict, out_dir: Path) -> None:
    windows = sorted(data.keys())
    alphas = [0.1, 0.3, 0.5]
    top_types = ["Conversational", "Summarization", "Code Generation"]

    fig, axes = plt.subplots(len(top_types), 1, figsize=(14, 4 * len(top_types)),
                             sharex=True)
    if len(top_types) == 1:
        axes = [axes]

    for ax, qt in zip(axes, top_types):
        actual = [data[w].get(qt, {}).get("count", 0) for w in windows]
        ax.plot(range(len(windows)), actual, color=COLORS[qt], linewidth=0.8,
                alpha=0.5, label="Actual")

        for alpha in alphas:
            forecasts = ewma_track(data, alpha)
            fc = forecasts[qt]
            mape = compute_mape(actual, fc)
            ax.plot(range(len(windows)), fc, linewidth=1.5,
                    label=f"EWMA α={alpha} (MAPE={mape:.1f}%)",
                    linestyle="--" if alpha == 0.1 else "-." if alpha == 0.5 else "-")

        ax.set_title(qt, fontsize=12)
        ax.set_ylabel("Requests / 5-min")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(alpha=0.3)

    step = 24
    ticks = list(range(0, len(windows), step))
    labels = [f"{(w * 5) // 60:02d}:00" for w in ticks]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right")
    axes[-1].set_xlabel("Time of Day")

    fig.suptitle("EWMA Forecast Tracking (Actual vs Predicted)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "plot8_ewma_tracking.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir / 'plot8_ewma_tracking.png'}")


def plot_busiest_windows(data: dict, out_dir: Path) -> None:
    windows = sorted(data.keys())
    window_totals = []
    for w in windows:
        total_tokens = sum(data[w].get(qt, {}).get("tokens", 0) for qt in TYPES)
        total_count = sum(data[w].get(qt, {}).get("count", 0) for qt in TYPES)
        h, m = divmod(w * 5, 60)
        window_totals.append((w, f"{h:02d}:{m:02d}", total_tokens, total_count))

    # Sort by total tokens descending
    ranked = sorted(window_totals, key=lambda x: x[2], reverse=True)
    top20 = ranked[:20]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Top-20 by tokens
    labels = [f"w{r[0]} ({r[1]})" for r in top20]
    tokens = [r[2] for r in top20]
    ax1.barh(range(len(top20)), tokens, color="#2196F3")
    ax1.set_yticks(range(len(top20)))
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total Tokens")
    ax1.set_title("Top-20 Windows by Total Tokens", fontsize=12)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

    # Top-20 by count
    ranked_count = sorted(window_totals, key=lambda x: x[3], reverse=True)
    top20_count = ranked_count[:20]
    labels_c = [f"w{r[0]} ({r[1]})" for r in top20_count]
    counts = [r[3] for r in top20_count]
    ax2.barh(range(len(top20_count)), counts, color="#4CAF50")
    ax2.set_yticks(range(len(top20_count)))
    ax2.set_yticklabels(labels_c, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Total Requests")
    ax2.set_title("Top-20 Windows by Request Count", fontsize=12)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.suptitle("Busiest Windows — 2024-05-14", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "plot9_busiest_windows.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir / 'plot9_busiest_windows.png'}")

    return ranked  # for the text summary


def plot_token_load(data: dict, out_dir: Path) -> None:
    """Stacked bar of total tokens per window, colored by type."""
    windows = sorted(data.keys())
    n = len(windows)
    series = {
        qt: [data[w].get(qt, {}).get("tokens", 0) for w in windows]
        for qt in TYPES
    }

    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = [0] * n
    for qt in TYPES:
        ax.bar(range(n), series[qt], bottom=bottom, width=1.0,
               color=COLORS[qt], label=qt, linewidth=0)
        bottom = [b + s for b, s in zip(bottom, series[qt])]

    ax.set_title("Token-Weighted GPU Load per 5-min Window", fontsize=13)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Total Tokens")
    ax.set_xlim(-0.5, n - 0.5)
    step = 24
    ticks = list(range(0, n, step))
    labels = [f"{(w * 5) // 60:02d}:00" for w in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_dir / "plot10_token_load.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir / 'plot10_token_load.png'}")


def print_summary(data: dict, burstiness: dict, ranked_windows: list) -> None:
    """Print key findings to stdout."""
    windows = sorted(data.keys())

    print("\n" + "=" * 70)
    print("DEEP TRACE ANALYSIS — KEY FINDINGS")
    print("=" * 70)

    # 1. Burstiness
    print("\n--- Per-Type Burstiness ---")
    print(f"{'Type':<20} {'Mean/win':>10} {'Std':>10} {'CV':>8} {'Peak/Trough':>12}")
    print("-" * 65)
    for qt in sorted(TYPES, key=lambda q: burstiness[q]["cv"], reverse=True):
        s = burstiness[qt]
        print(f"{qt:<20} {s['mean']:>10,.0f} {s['std']:>10,.0f} "
              f"{s['cv']:>8.3f} {s['peak_trough_ratio']:>11.1f}×")

    # 2. EWMA MAPE for α = 0.3
    print("\n--- EWMA Forecast Accuracy (α = 0.3) ---")
    forecasts = ewma_track(data, 0.3)
    for qt in TYPES:
        actual = [data[w].get(qt, {}).get("count", 0) for w in windows]
        mape = compute_mape(actual, forecasts[qt])
        print(f"  {qt:<20} MAPE = {mape:.1f}%")

    # 3. Top-5 busiest windows
    print("\n--- Top-5 Busiest Windows (by total tokens) ---")
    print(f"{'Rank':>4} {'Window':>8} {'Time':>6} {'Tokens':>14} {'Requests':>10}")
    print("-" * 50)
    for i, (w, t, tok, cnt) in enumerate(ranked_windows[:5]):
        print(f"{i+1:>4} {w:>8} {t:>6} {tok:>14,} {cnt:>10,}")

    # 4. Mix stability
    print("\n--- Mix Stability (% share range across windows) ---")
    for qt in TYPES:
        shares = []
        for w in windows:
            total = sum(data[w].get(q, {}).get("count", 0) for q in TYPES)
            c = data[w].get(qt, {}).get("count", 0)
            shares.append(100 * c / total if total > 0 else 0)
        print(f"  {qt:<20} {min(shares):.1f}% — {max(shares):.1f}%  "
              f"(range: {max(shares) - min(shares):.1f}pp)")

    print("\n" + "=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep trace analysis")
    parser.add_argument("--bucketed", required=True, help="Path to trace_bucketed.csv")
    parser.add_argument("--out-dir", default="out/trace_deep")
    args = parser.parse_args()

    bucketed_path = Path(args.bucketed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not bucketed_path.exists():
        print(f"ERROR: {bucketed_path} not found")
        sys.exit(1)

    print(f"Loading {bucketed_path} ...")
    data = load_bucketed(bucketed_path)
    print(f"Loaded {len(data)} windows.")

    print("\nGenerating plots ...")
    plot_mix_stability(data, out_dir)
    burstiness = compute_burstiness(data)
    plot_burstiness(burstiness, out_dir)
    plot_ewma(data, out_dir)
    ranked = plot_busiest_windows(data, out_dir)
    plot_token_load(data, out_dir)

    print_summary(data, burstiness, ranked)
    print(f"\nAll done! Check {out_dir}")


if __name__ == "__main__":
    main()