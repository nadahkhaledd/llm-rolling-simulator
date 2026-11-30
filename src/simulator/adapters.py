from __future__ import annotations

from typing import Callable

from llm_resource_allocation.algorithms.agh import run_agh
from llm_resource_allocation.algorithms.gh import run_gh
from llm_resource_allocation.algorithms.gh_phase1 import GHPhase1Config
from llm_resource_allocation.domain.types import ProblemInstance
from llm_resource_allocation.math.objective import ObjectiveBreakdown
from llm_resource_allocation.math.placement import PlacementDecisionState
from llm_resource_allocation.optimization.pdm_run import execute_and_record_pdm_run
from llm_resource_allocation.optimization.problem_data import PdmProblemData
from llm_resource_allocation.optimization.solver import SolverBackend, SolverConfig

RESIDUAL_TOLERANCE = 1e-6


def _stage1_gh(
    instance: ProblemInstance,
    phase1: GHPhase1Config,
    seed: int,
    **_kwargs,
) -> tuple[bool, ObjectiveBreakdown | None, PlacementDecisionState | None]:
    result = run_gh(instance, phase1)
    if not result.independently_feasible or result.objective_breakdown is None:
        return False, result.objective_breakdown, None
    return True, result.objective_breakdown, result.placement_decisions


def _stage1_agh(
    instance: ProblemInstance,
    phase1: GHPhase1Config,
    seed: int,
    *,
    agh_seeds: int = 1,
    **_kwargs,
) -> tuple[bool, ObjectiveBreakdown | None, PlacementDecisionState | None]:
    """Run AGH with multiple independent seeds, keep the lowest-cost result.

    run_agh() does not expose trial count or early-stopping threshold:
    - Random start count R is hardcoded via compute_adaptive_agh_random_start_count()
      (R=20 for scale<=500, down to R=3 for scale>5000).
    - Early-stopping cutoff is AGH_MAX_CONSECUTIVE_NONIMPROVING_STARTS=5.
    - GHPhase1Config only has budget_fraction — no trial-related fields.
    Multi-seed workaround: each seed produces an independent multistart run
    (8 deterministic + up to R random starts). With N seeds we explore N
    independent ordering spaces.
    """
    best_cost: float | None = None
    best: tuple[bool, ObjectiveBreakdown | None, PlacementDecisionState | None] = (
        False, None, None,
    )
    for i in range(agh_seeds):
        result = run_agh(instance, phase1, random_seed=seed + i)
        if not result.completed or result.final_objective_breakdown is None:
            continue
        cost = result.final_objective_breakdown.total
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best = (True, result.final_objective_breakdown, result.final_placement)
    return best


def _stage1_milp(
    instance: ProblemInstance,
    phase1: GHPhase1Config,
    seed: int,
    *,
    milp_time_limit: float | None = None,
    solver_backend: SolverBackend = SolverBackend.HIGHS,
    **_kwargs,
) -> tuple[bool, ObjectiveBreakdown | None, PlacementDecisionState | None]:
    solver_cfg = SolverConfig(backend=solver_backend)
    if milp_time_limit is not None:
        solver_cfg = SolverConfig(
            backend=solver_backend,
            time_limit_seconds=milp_time_limit,
        )
    run = execute_and_record_pdm_run(PdmProblemData(instance), solver_cfg)
    if not run.accepted_run:
        return False, run.scientific_evidence.objective_breakdown, None
    return True, run.scientific_evidence.objective_breakdown, run.solution


STAGE1_SOLVERS: dict[str, Callable] = {
    "gh": _stage1_gh,
    "agh": _stage1_agh,
    "milp": _stage1_milp,
}
