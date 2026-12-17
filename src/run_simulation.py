from __future__ import annotations

from pathlib import Path

from cli import build_base_instance, build_output_paths, build_parser
from llm_resource_allocation.optimization.solver import SolverBackend
from simulator import (
    TYPE_MAP_2x2x2,
    TYPE_MAP_6x6x10,
    apply_ewma,
    busiest_windows,
    load_azure_windows,
    load_trace_from_azure_csv,
    load_trace_from_json,
    run_per_window_protocol,
    run_rolling_horizon,
    write_per_window_csv,
    write_per_window_summary_csv,
    write_stage1_csv,
    write_summary_csv,
    write_window_csv,
)


def _select_type_map(dimensions: tuple[int, ...] | None) -> dict[str, list[str]]:
    if dimensions is None or dimensions[0] == 2:
        return TYPE_MAP_2x2x2
    return TYPE_MAP_6x6x10


def _run_static(args, base, trace, backend, dimensions) -> None:
    stage1_results, per_window, summaries = run_rolling_horizon(
        base, trace, args.methods,
        budget_fraction=args.budget_fraction, seed=args.seed,
        milp_time_limit=args.time_limit,
        agh_seeds=args.agh_seeds,
        solver_backend=backend,
    )

    run_label, window_csv, summary_csv = build_output_paths(args, dimensions, len(trace))
    stage1_csv = window_csv.parent / f"stage1_{window_csv.name.removeprefix('windows_')}"

    write_stage1_csv(stage1_results, stage1_csv)
    write_window_csv(per_window, window_csv)
    write_summary_csv(summaries, summary_csv)

    print(f"\n=== Stage 1 results ===")
    for s1 in stage1_results:
        cost_str = f"${s1.total_cost:.4f}" if s1.total_cost else "N/A"
        c4_c1_str = ""
        if s1.gpu_rental and s1.gpu_rental > 0 and s1.delay_penalty is not None:
            ratio = s1.delay_penalty / s1.gpu_rental
            c4_c1_str = f"  C4/C1={ratio:.1f}x"
        print(f"  {s1.method:6} cost={cost_str}{c4_c1_str}  "
              f"feasible={s1.feasible}  time={s1.runtime_seconds:.3f}s")

    print(f"\n=== Horizon summary  [{run_label}] ===")
    header = (f"{'method':6} {'windows':8} {'feas':5} {'sum_cost':>14} "
              f"{'mean_cost':>12} {'mean_rt_s':>10} {'viol%':>7}")
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(f"{s.method:6} {s.windows:8d} {s.feasible_windows:5d} "
              f"{s.total_cost_sum:14.4f} {s.mean_cost_per_window:12.4f} "
              f"{s.mean_runtime_seconds:10.5f} "
              f"{100.0 * s.violation_rate:7.2f}")

    print(f"\nCSV written to: {stage1_csv}")
    print(f"CSV written to: {window_csv}")
    print(f"CSV written to: {summary_csv}")


def _run_per_window(args, base, backend, dimensions) -> None:
    if not args.azure_csv:
        raise SystemExit("--protocol per-window requires --azure-csv (needs per-request tokens)")

    type_map = _select_type_map(dimensions)
    print(f"Type mapping  : {type_map}")
    print(f"EWMA alpha    : {args.ewma_alpha}")
    print(f"Patience      : {args.patience}")

    print(f"Loading windows from Azure CSV ...")
    raw_windows = load_azure_windows(args.azure_csv, day=args.day)
    print(f"  {len(raw_windows)} windows loaded")

    forecast_windows = apply_ewma(raw_windows, alpha=args.ewma_alpha)

    nominal_arrivals = (
        sum(w.total_requests for w in forecast_windows) / len(forecast_windows)
    )
    print(f"  Nominal (mean) arrivals per window: {nominal_arrivals:.0f}")

    if args.busiest > 0:
        ranked = sorted(forecast_windows, key=lambda w: w.total_requests, reverse=True)
        forecast_windows = ranked[:args.busiest]
        print(f"  Keeping {args.busiest} busiest windows")

    print("Running per-window protocol ...")
    results, summaries = run_per_window_protocol(
        base, forecast_windows, type_map, args.methods,
        window_minutes=5,
        budget_fraction=args.budget_fraction, seed=args.seed,
        milp_time_limit=args.time_limit,
        agh_seeds=args.agh_seeds,
        patience=args.patience,
        solver_backend=backend,
        nominal_arrivals=nominal_arrivals,
    )

    size = f"{dimensions[0]}x{dimensions[1]}x{dimensions[2]}" if dimensions else "2x2x2"
    out_dir = Path(args.out_dir) / size
    methods_part = "-".join(args.methods)
    if args.busiest > 0:
        window_part = f"busiest{args.busiest}"
    else:
        window_part = f"full-{len(forecast_windows)}w"
    tag = f"perwindow_{window_part}_{methods_part}"

    pw_csv = out_dir / f"perwindow_{tag}.csv"
    pw_summary_csv = out_dir / f"summary_{tag}.csv"

    write_per_window_csv(results, pw_csv)
    write_per_window_summary_csv(summaries, pw_summary_csv)

    print(f"\n=== Per-window summary ===")
    header = (f"{'method':6} {'windows':8} {'feas':5} {'sum_cost':>14} "
              f"{'mean_cost':>12} {'mean_rt_s':>10} {'changes':>8}")
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(f"{s.method:6} {s.windows:8d} {s.feasible_windows:5d} "
              f"{s.total_cost_sum:14.4f} {s.mean_cost_per_window:12.4f} "
              f"{s.mean_runtime_seconds:10.5f} "
              f"{s.incumbent_changes:8d}")

    print(f"\nCSV written to: {pw_csv}")
    print(f"CSV written to: {pw_summary_csv}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dimensions = tuple(args.dimensions) if args.dimensions else None
    base = build_base_instance(dimensions)

    backend = SolverBackend.GUROBI if args.solver == "gurobi" else SolverBackend.HIGHS

    print(f"Protocol      : {args.protocol}")
    print(f"Base instance : {base.id} ({len(base.queries)}Q x "
          f"{len(base.models)}M x {len(base.gpu_tiers)}T)")
    print(f"Methods       : {', '.join(args.methods)}")
    if "agh" in args.methods:
        print(f"AGH seeds     : {args.agh_seeds}")
    if "milp" in args.methods:
        print(f"Solver        : {backend.name}")

    if args.protocol == "per-window":
        _run_per_window(args, base, backend, dimensions)
    else:
        if args.azure_csv:
            print(f"Reading Azure CSV: {args.azure_csv} (day={args.day}) ...")
            trace = load_trace_from_azure_csv(args.azure_csv, day=args.day)
            trace_label = f"azure-{args.day}"
        elif args.trace:
            trace = load_trace_from_json(args.trace)
            trace_label = f"file:{Path(args.trace).name}"
        else:
            parser.error("provide --trace or --azure-csv")

        if args.busiest > 0:
            trace = busiest_windows(trace, args.busiest)
            trace_label += f"|busiest:{args.busiest}"

        print(f"Trace         : {trace_label}  ->  {len(trace)} windows")
        print("Running ...")
        _run_static(args, base, trace, backend, dimensions)


if __name__ == "__main__":
    main()