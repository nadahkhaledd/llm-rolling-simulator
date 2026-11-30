"""Stage-2 routing LP: fix deployment, re-optimize routing only.

Given a Stage-1 deployment (y, z, q, w), builds the full Pyomo P_DM model
on the scaled instance, fixes deployment variables, and solves the resulting
LP for routing fractions (x), unmet demand (u), and auxiliary products (v).
"""

from __future__ import annotations

from llm_resource_allocation.domain.types import ProblemInstance
from llm_resource_allocation.math.objective import ObjectiveBreakdown, PaperVersion
from llm_resource_allocation.math.placement import PlacementDecisionState
from llm_resource_allocation.optimization.extraction import (
    extract_raw_pdm_solution_from_pyomo,
    normalize_raw_pdm_solution,
)
from llm_resource_allocation.optimization.problem_data import PdmProblemData
from llm_resource_allocation.optimization.pyomo_pdm import build_pdm_pyomo_model
from llm_resource_allocation.optimization.solver import (
    NoSolverIncumbentError,
    SolverBackend,
    SolverConfig,
    require_solver_incumbent,
    solve_pyomo_model,
)
from llm_resource_allocation.validation.placement import validate_placement


def _fix_deployment(model: object, deployment: PlacementDecisionState) -> None:
    """Fix y, q, w, z in the Pyomo model to their Stage-1 values.

    After fixing, only x (routing), u (unmet), and v (auxiliary) remain
    as free variables. Since w is binary-fixed, McCormick constraints
    force v = x * w*, making the problem a pure LP.
    """
    for key in model.y:
        model.y[key].fix(deployment.gpu_counts.get(key, 0))
    for key in model.q:
        model.q[key].fix(deployment.deployment_indicators.get(key, 0))
    for key in model.w:
        model.w[key].fix(deployment.configuration_selectors.get(key, 0))
    for key in model.z:
        model.z[key].fix(deployment.admission_indicators.get(key, 0))


def solve_routing_lp(
    instance: ProblemInstance,
    deployment: PlacementDecisionState,
    solver_backend: SolverBackend = SolverBackend.HIGHS,
) -> tuple[bool, ObjectiveBreakdown | None, float]:
    """Fix Stage-1 deployment and solve the routing LP.

    Returns (feasible, objective_breakdown, total_residual_demand).
    """
    problem_data = PdmProblemData(instance)
    model = build_pdm_pyomo_model(problem_data, PaperVersion.V2)
    _fix_deployment(model, deployment)

    solver_cfg = SolverConfig(backend=solver_backend)
    solver_result = solve_pyomo_model(model, solver_cfg)

    try:
        require_solver_incumbent(solver_result)
    except NoSolverIncumbentError:
        return False, None, 0.0

    raw = extract_raw_pdm_solution_from_pyomo(model, problem_data)
    solution = normalize_raw_pdm_solution(raw, problem_data)
    report = validate_placement(instance, solution, PaperVersion.V2)

    residual = sum(
        abs(d.signed_residual) for d in report.demand_balance_diagnostics
    )
    return report.is_feasible, report.objective_breakdown, residual
