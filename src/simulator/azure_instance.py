from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from llm_resource_allocation.domain.types import ProblemInstance

from simulator.trace_loader import WindowAggregate


def build_window_instance(
    window: WindowAggregate,
    base: ProblemInstance,
    type_map: Mapping[str, Sequence[str]],
    window_minutes: int = 5,
    nominal_arrivals: float | None = None,
) -> ProblemInstance:
    base_total_rate = sum(q.arrival_rate_per_hour for q in base.queries)
    new_queries = []

    for query in base.queries:
        mapped = type_map.get(query.id, ())
        if not mapped:
            new_queries.append(replace(query, arrival_rate_per_hour=1e-6))
            continue

        mapped_arrivals = sum(
            window.per_type_arrivals.get(t, 0.0) for t in mapped
        )

        if nominal_arrivals is not None and nominal_arrivals > 0:
            hourly_rate = base_total_rate * mapped_arrivals / nominal_arrivals
        else:
            hourly_rate = mapped_arrivals * 60.0 / window_minutes

        new_queries.append(replace(
            query,
            arrival_rate_per_hour=max(hourly_rate, 1e-6),
        ))

    return replace(
        base,
        id=f"{base.id}_w{window.window_idx:03d}",
        queries=tuple(new_queries),
    )


TYPE_MAP_2x2x2: dict[str, list[str]] = {
    "q_short": ["Conversational", "Translation", "Math Solving"],
    "q_long": ["Summarization", "Code Generation"],
}

TYPE_MAP_6x6x10: dict[str, list[str]] = {
    "q_short": ["Conversational"],
    "q_long": ["Summarization"],
    "q_short_0003": ["Code Generation"],
    "q_long_0004": ["Translation"],
    "q_short_0005": ["Math Solving"],
}