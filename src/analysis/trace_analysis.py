from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from bucketing import ALL_TEXT_TYPES, DEFAULT_CONFIG, QueryType, classify_request

try:
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    print("ERROR: matplotlib not found.  Install with:")
    print("  pip install matplotlib")
    sys.exit(1)

QUERY_TYPES: list[QueryType] = ALL_TEXT_TYPES
# Synthetic types
SYNTHETIC_TYPES = ["Image Generation", "Video Generation"]

COLORS = {
    "Summarization":    "#2196F3",
    "Code Generation":  "#4CAF50",
    "Translation":      "#FF9800",
    "Math Solving":     "#9C27B0",
    "Conversational":   "#795548",
    "Other":            "#607D8B",
    "Image Generation": "#E91E63",
    "Video Generation": "#00BCD4",
}


@dataclass
class WindowBucket:
    """Counts and token totals for one (window_index, query_type) cell."""
    count: int = 0
    total_context: int = 0
    total_generated: int = 0

    @property
    def total_tokens(self) -> int:
        return self.total_context + self.total_generated


def load_and_classify(
    trace_path: Path,
    day: str,
    window_minutes: int,
) -> dict[int, dict[QueryType, WindowBucket]]:
    """Read the CSV, filter to `day`, classify each request, bucket by window.

    Returns: {window_index: {query_type: WindowBucket}}
    """
    windows_per_day = (24 * 60) // window_minutes
    # Pre-build structure
    data: dict[int, dict[QueryType, WindowBucket]] = {
        w: {qt: WindowBucket() for qt in QUERY_TYPES}
        for w in range(windows_per_day)
    }

    total_rows = 0
    day_rows = 0
    t0 = time.perf_counter()

    with trace_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_rows += 1
            ts = row["TIMESTAMP"].strip()
            if not ts.startswith(day):
                continue
            day_rows += 1

            ctx = int(row["ContextTokens"])
            gen = int(row["GeneratedTokens"])
            dt = datetime.fromisoformat(ts.split("+")[0])
            window_idx = (dt.hour * 60 + dt.minute) // window_minutes

            qtype = classify_request(ctx, gen, DEFAULT_CONFIG)
            bucket = data[window_idx][qtype]
            bucket.count += 1
            bucket.total_context += ctx
            bucket.total_generated += gen

            if day_rows % 500_000 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  ... {day_rows:,} day rows processed ({elapsed:.1f}s)")

    elapsed = time.perf_counter() - t0
    print(f"Done: {total_rows:,} total rows, {day_rows:,} for {day} "
          f"({elapsed:.1f}s)")
    return data


def windows_range(data: dict, window_minutes: int) -> list[str]:
    """Build HH:MM labels for x-axis."""
    n = (24 * 60) // window_minutes
    labels = []
    for w in range(n):
        h, m = divmod(w * window_minutes, 60)
        labels.append(f"{h:02d}:{m:02d}")
    return labels


def rebin_hourly(
    data: dict[int, dict[QueryType, WindowBucket]],
    window_minutes: int,
) -> dict[int, dict[QueryType, WindowBucket]]:
    """Re-aggregate 5-min windows into 1-hour windows."""
    factor = 60 // window_minutes
    hourly: dict[int, dict[QueryType, WindowBucket]] = {}
    for w, types in data.items():
        h = w // factor
        if h not in hourly:
            hourly[h] = {qt: WindowBucket() for qt in QUERY_TYPES}
        for qt, bucket in types.items():
            hb = hourly[h][qt]
            hb.count += bucket.count
            hb.total_context += bucket.total_context
            hb.total_generated += bucket.total_generated
    return hourly


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot1_total_arrivals(
    data: dict[int, dict[QueryType, WindowBucket]],
    day: str,
    window_minutes: int,
    out_dir: Path,
) -> None:
    n = (24 * 60) // window_minutes
    totals = [
        sum(data[w][qt].count for qt in QUERY_TYPES) for w in range(n)
    ]
    labels = windows_range(data, window_minutes)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(range(n), totals, color="#2196F3", linewidth=1.2)
    ax.fill_between(range(n), totals, alpha=0.15, color="#2196F3")
    ax.set_title(f"Total Request Arrivals per {window_minutes}-min Window — {day}",
                 fontsize=13)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Requests")
    ax.set_xlim(0, n - 1)
    # Show every 2 hours on x-axis
    step = 120 // window_minutes
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir, "plot1_total_arrivals")


def plot2_stacked_arrivals(
    data: dict[int, dict[QueryType, WindowBucket]],
    day: str,
    window_minutes: int,
    out_dir: Path,
) -> None:
    n = (24 * 60) // window_minutes
    series = {
        qt: [data[w][qt].count for w in range(n)] for qt in QUERY_TYPES
    }
    labels = windows_range(data, window_minutes)

    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = [0] * n
    for qt in QUERY_TYPES:
        ax.bar(range(n), series[qt], bottom=bottom, width=1.0,
               color=COLORS[qt], label=qt, linewidth=0)
        bottom = [b + s for b, s in zip(bottom, series[qt])]

    ax.set_title(f"Arrivals by Query Type per {window_minutes}-min Window — {day}",
                 fontsize=13)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Requests")
    ax.set_xlim(-0.5, n - 0.5)
    step = 120 // window_minutes
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir, "plot2_stacked_arrivals")


def plot3_stacked_tokens(
    data: dict[int, dict[QueryType, WindowBucket]],
    day: str,
    window_minutes: int,
    out_dir: Path,
) -> None:
    n = (24 * 60) // window_minutes
    series = {
        qt: [data[w][qt].total_tokens for w in range(n)] for qt in QUERY_TYPES
    }
    labels = windows_range(data, window_minutes)

    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = [0] * n
    for qt in QUERY_TYPES:
        ax.bar(range(n), series[qt], bottom=bottom, width=1.0,
               color=COLORS[qt], label=qt, linewidth=0)
        bottom = [b + s for b, s in zip(bottom, series[qt])]

    ax.set_title(f"Total Tokens by Query Type per {window_minutes}-min Window — {day}",
                 fontsize=13)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Tokens")
    ax.set_xlim(-0.5, n - 0.5)
    step = 120 // window_minutes
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir, "plot3_stacked_tokens")


def plot4_ranking(
    data: dict[int, dict[QueryType, WindowBucket]],
    day: str,
    out_dir: Path,
) -> None:
    daily_arrivals = {qt: 0 for qt in QUERY_TYPES}
    daily_tokens = {qt: 0 for qt in QUERY_TYPES}
    for w_data in data.values():
        for qt, bucket in w_data.items():
            daily_arrivals[qt] += bucket.count
            daily_tokens[qt] += bucket.total_tokens

    # Sort by arrivals descending
    sorted_by_arrivals = sorted(QUERY_TYPES, key=lambda qt: daily_arrivals[qt], reverse=True)
    sorted_by_tokens = sorted(QUERY_TYPES, key=lambda qt: daily_tokens[qt], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Arrivals ranking
    vals = [daily_arrivals[qt] for qt in sorted_by_arrivals]
    colors = [COLORS[qt] for qt in sorted_by_arrivals]
    bars = ax1.barh(range(len(sorted_by_arrivals)), vals, color=colors)
    ax1.set_yticks(range(len(sorted_by_arrivals)))
    ax1.set_yticklabels(sorted_by_arrivals)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total Requests")
    ax1.set_title(f"Ranking by Arrivals — {day}", fontsize=12)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:,}", va="center", fontsize=9)

    # Token ranking
    vals = [daily_tokens[qt] for qt in sorted_by_tokens]
    colors = [COLORS[qt] for qt in sorted_by_tokens]
    bars = ax2.barh(range(len(sorted_by_tokens)), vals, color=colors)
    ax2.set_yticks(range(len(sorted_by_tokens)))
    ax2.set_yticklabels(sorted_by_tokens)
    ax2.invert_yaxis()
    ax2.set_xlabel("Total Tokens")
    ax2.set_title(f"Ranking by Tokens — {day}", fontsize=12)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val/1e6:.1f}M", va="center", fontsize=9)

    fig.suptitle("Query Type Ranking (conv trace)", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "plot4_ranking")


def plot5_5min_vs_1h(
    data_5min: dict[int, dict[QueryType, WindowBucket]],
    day: str,
    window_minutes: int,
    out_dir: Path,
) -> None:
    n5 = (24 * 60) // window_minutes
    totals_5min = [
        sum(data_5min[w][qt].count for qt in QUERY_TYPES) for w in range(n5)
    ]

    # Rebin to hourly
    hourly = rebin_hourly(data_5min, window_minutes)
    n1h = 24
    totals_1h = [
        sum(hourly[h][qt].count for qt in QUERY_TYPES) for h in range(n1h)
    ]
    # Normalize hourly to per-5-min rate for comparable y-axis
    factor = 60 // window_minutes
    totals_1h_rate = [t / factor for t in totals_1h]

    fig, ax = plt.subplots(figsize=(14, 5))

    # 5-min as thin line
    x5 = [w * window_minutes / 60 for w in range(n5)]  # hours
    ax.plot(x5, totals_5min, color="#2196F3", linewidth=0.8, alpha=0.7,
            label=f"{window_minutes}-min windows")

    # Hourly as step function
    x1h = list(range(24))
    ax.step([h + 0.5 for h in x1h], totals_1h_rate, where="mid",
            color="#E91E63", linewidth=2, label="1-hour average (per 5-min rate)")

    ax.set_title(f"5-min vs 1-hour Resolution — {day}", fontsize=13)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel(f"Requests per {window_minutes}-min Window")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 2))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    _save(fig, out_dir, "plot5_5min_vs_1h_overlay")

def write_summary_csv(
    data: dict[int, dict[QueryType, WindowBucket]],
    window_minutes: int,
    out_dir: Path,
) -> None:
    path = out_dir / "trace_bucketed.csv"
    n = (24 * 60) // window_minutes
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "window_index", "window_start", "query_type",
            "count", "total_context_tokens", "total_generated_tokens",
            "total_tokens",
        ])
        for w in range(n):
            h, m = divmod(w * window_minutes, 60)
            start = f"{h:02d}:{m:02d}"
            for qt in QUERY_TYPES:
                b = data[w][qt]
                writer.writerow([
                    w, start, qt,
                    b.count, b.total_context, b.total_generated, b.total_tokens,
                ])
    print(f"  Saved: {path}")


def print_daily_summary(data: dict[int, dict[QueryType, WindowBucket]]) -> None:
    totals: dict[str, dict[str, int]] = {}
    for qt in QUERY_TYPES:
        totals[qt] = {"count": 0, "context": 0, "generated": 0}
    for w_data in data.values():
        for qt, bucket in w_data.items():
            totals[qt]["count"] += bucket.count
            totals[qt]["context"] += bucket.total_context
            totals[qt]["generated"] += bucket.total_generated

    grand_count = sum(t["count"] for t in totals.values())
    print("\n--- Daily Summary ---")
    print(f"{'Type':<20} {'Requests':>12} {'%':>7} {'AvgCtx':>10} {'AvgGen':>10}")
    print("-" * 65)
    for qt in QUERY_TYPES:
        t = totals[qt]
        pct = 100 * t["count"] / grand_count if grand_count else 0
        avg_ctx = t["context"] / t["count"] if t["count"] else 0
        avg_gen = t["generated"] / t["count"] if t["count"] else 0
        print(f"{qt:<20} {t['count']:>12,} {pct:>6.1f}% {avg_ctx:>10,.0f} {avg_gen:>10,.0f}")
    print("-" * 65)
    print(f"{'TOTAL':<20} {grand_count:>12,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Azure trace analysis")
    parser.add_argument("--trace", required=True, help="Path to conv CSV")
    parser.add_argument("--day", default="2024-05-14", help="Day to analyze")
    parser.add_argument("--window-minutes", type=int, default=5)
    parser.add_argument("--out-dir", default="out/trace_analysis")
    args = parser.parse_args()

    trace_path = Path(args.trace).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not trace_path.exists():
        print(f"ERROR: {trace_path} not found")
        sys.exit(1)

    print(f"Loading {trace_path} for day {args.day} ...")
    data = load_and_classify(trace_path, args.day, args.window_minutes)

    print_daily_summary(data)

    print("\nGenerating plots ...")
    plot1_total_arrivals(data, args.day, args.window_minutes, out_dir)
    plot2_stacked_arrivals(data, args.day, args.window_minutes, out_dir)
    plot3_stacked_tokens(data, args.day, args.window_minutes, out_dir)
    plot4_ranking(data, args.day, out_dir)
    plot5_5min_vs_1h(data, args.day, args.window_minutes, out_dir)

    write_summary_csv(data, args.window_minutes, out_dir)

    print("\nAll done! Check", out_dir)


if __name__ == "__main__":
    main()