from __future__ import annotations

import time
from dataclasses import replace
from typing import Sequence

from llm_resource_allocation.algorithms.gh_phase1 import GHPhase1Config
from llm_resource_allocation.domain.types import ProblemInstance
from llm_resource_allocation.math.placement import PlacementDecisionState
from llm_resource_allocation.optimization.solver import SolverBackend

from simulator.adapters import RESIDUAL_TOLERANCE, STAGE1_SOLVERS
from simulator.models import HorizonSummary, Stage1Result, WindowResult
from simulator.routing_optimizer import solve_routing_lp


def scale_instance_load(
    base: ProblemInstance, load_multiplier: float
) -> ProblemInstance:
    scaled_queries = tuple(
        replace(q, arrival_rate_per_hour=q.arrival_rate_per_hour * load_multiplier)
        for q in base.queries
    )
    return replace(base, queries=scaled_queries)


def _run_stage1(
    base: ProblemInstance,
    method: str,
    phase1: GHPhase1Config,
    seed: int,
    *,
    milp_time_limit: float | None = None,
    agh_seeds: int = 1,
    solver_backend: SolverBackend = SolverBackend.HIGHS,
) -> tuple[Stage1Result, PlacementDecisionState | None]:
    if method not in STAGE1_SOLVERS:
        raise ValueError(
            f"unknown method {method!r}; choose from {sorted(STAGE1_SOLVERS)}"
        )
    solver = STAGE1_SOLVERS[method]
    start = time.perf_counter()
    feasible, breakdown, placement = solver(
        base, phase1, seed,
        milp_time_limit=milp_time_limit,
        agh_seeds=agh_seeds,
        solver_backend=solver_backend,
    )
    elapsed = time.perf_counter() - start

    if breakdown is None:
        result = Stage1Result(
            method=method, feasible=False,
            total_cost=None, gpu_rental=None, model_storage=None,
            data_storage=None, delay_penalty=None, unmet_penalty=None,
            runtime_seconds=elapsed,
        )
        return result, None

    result = Stage1Result(
        method=method, feasible=feasible,
        total_cost=breakdown.total,
        gpu_rental=breakdown.gpu_rental_cost,
        model_storage=breakdown.model_storage_cost,
        data_storage=breakdown.data_storage_cost,
        delay_penalty=breakdown.delay_penalty,
        unmet_penalty=breakdown.unmet_demand_penalty,
        runtime_seconds=elapsed,
    )
    return result, placement


def _run_stage2_window(
    base: ProblemInstance,
    window_index: int,
    load_multiplier: float,
    method: str,
    placement: PlacementDecisionState,
    solver_backend: SolverBackend = SolverBackend.HIGHS,
) -> WindowResult:
    instance = scale_instance_load(base, load_multiplier)
    start = time.perf_counter()
    feasible, breakdown, residual = solve_routing_lp(
        instance, placement, solver_backend,
    )
    elapsed = time.perf_counter() - start

    if breakdown is None:
        return WindowResult(
            window_index=window_index, load_multiplier=load_multiplier,
            method=method, feasible=False,
            total_cost=None, gpu_rental=None, model_storage=None,
            data_storage=None, delay_penalty=None, unmet_penalty=None,
            total_residual_demand=residual, runtime_seconds=elapsed,
        )
    return WindowResult(
        window_index=window_index, load_multiplier=load_multiplier,
        method=method, feasible=feasible,
        total_cost=breakdown.total,
        gpu_rental=breakdown.gpu_rental_cost,
        model_storage=breakdown.model_storage_cost,
        data_storage=breakdown.data_storage_cost,
        delay_penalty=breakdown.delay_penalty,
        unmet_penalty=breakdown.unmet_demand_penalty,
        total_residual_demand=residual, runtime_seconds=elapsed,
    )


def run_rolling_horizon(
    base: ProblemInstance,
    trace: Sequence[float],
    methods: Sequence[str],
    *,
    budget_fraction: float = 0.8,
    seed: int = 37,
    milp_time_limit: float | None = None,
    agh_seeds: int = 1,
    solver_backend: SolverBackend = SolverBackend.HIGHS,
) -> tuple[list[Stage1Result], list[WindowResult], list[HorizonSummary]]:
    phase1 = GHPhase1Config(budget_fraction=budget_fraction)
    stage1_results: list[Stage1Result] = []
    per_window: list[WindowResult] = []
    summaries: list[HorizonSummary] = []

    for method in methods:
        print(f"  [{method}] Stage 1 — solving on nominal demand ...")
        s1, placement = _run_stage1(
            base, method, phase1, seed,
            milp_time_limit=milp_time_limit,
            agh_seeds=agh_seeds,
            solver_backend=solver_backend,
        )
        stage1_results.append(s1)
        print(f"  [{method}] Stage 1 done: cost={s1.total_cost}, "
              f"feasible={s1.feasible}, time={s1.runtime_seconds:.2f}s")

        if placement is None:
            print(f"  [{method}] Stage 1 infeasible — skipping Stage 2")
            summaries.append(_summarize(method, [], s1))
            continue

        method_results: list[WindowResult] = []
        for index, multiplier in enumerate(trace):
            print(f"  [{method}] Window {index+1}/{len(trace)} "
                  f"(load={multiplier:.3f}) ...", end="", flush=True)
            result = _run_stage2_window(
                base, index, multiplier, method, placement, solver_backend,
            )
            method_results.append(result)
            per_window.append(result)
            status = "OK" if result.feasible else "INFEASIBLE"
            cost_str = f"${result.total_cost:.2f}" if result.total_cost else "N/A"
            print(f" {status} cost={cost_str} time={result.runtime_seconds:.3f}s")

        summaries.append(_summarize(method, method_results, s1))

    return stage1_results, per_window, summaries


def _summarize(
    method: str,
    results: Sequence[WindowResult],
    stage1: Stage1Result,
) -> HorizonSummary:
    windows = len(results)
    feasible = [r for r in results if r.feasible and r.total_cost is not None]
    costs = [r.total_cost for r in feasible]
    runtimes = [r.runtime_seconds for r in results]
    violations = sum(
        1 for r in results if r.total_residual_demand > RESIDUAL_TOLERANCE
    )
    total_cost_sum = float(sum(costs)) if costs else 0.0
    mean_cost = total_cost_sum / len(costs) if costs else 0.0
    mean_runtime = sum(runtimes) / windows if windows else 0.0
    return HorizonSummary(
        method=method,
        windows=windows,
        feasible_windows=len(feasible),
        total_cost_sum=total_cost_sum,
        mean_cost_per_window=mean_cost,
        mean_runtime_seconds=mean_runtime,
        violation_rate=violations / windows if windows else 0.0,
        stage1_total_cost=stage1.total_cost,
        stage1_runtime_seconds=stage1.runtime_seconds,
    )
